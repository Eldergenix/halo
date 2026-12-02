#!/usr/bin/env python
"""Day 2 checks for Muse-Glimmer-30B: probe requests in, one pass/fail report out.

    python scripts/environments/signoff/glimmer_checks.py requests --output requests.json
    python scripts/environments/signoff/glimmer_checks.py trainer --probes probes.json --output report.json

``requests`` writes SignOff episode openings exactly as the environment renders them (system turn, user turn, the 19
tool schemas). The vLLM side (examples/grpo/environmental/muse_glimmer/server_probe.py) samples and scores them.
``trainer`` loads the checkpoint in transformers on a GPU and checks four things:

- parser: every first reply parsed into tool calls or a STATUS line, with no chat-protocol markup in the content;
- log-prob parity: the server's log-probs of its own sampled tokens against the full forward's (``sampling/logratio_
  mean`` should sit near 0 in training, so a large gap here means the trainer would score another distribution);
- chunked head: Halo's hidden-state head path (``use_chunked_grpo_logprobs``) against the full forward on real weights;
- LoRA targets: the env-GRPO config's regex hits 7 projections in each of the 52 text layers and nothing else.

The gap bars are this project's, set before any measurement; Halo fixes none. Weight push needs a trainer and a server
at once and is checked in the HF Jobs smoke instead.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

import torch
import yaml
from transformers import MuseGlimmerForConditionalGeneration

from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.tasks.signoff.environment import SignOffEnvironment
from halo.environments.tasks.signoff.generator import build_scenarios, to_dataset_row
from halo.environments.tasks.signoff.teacher_data import to_conversation
from halo.models.head_transform import resolve_head_transform

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "meta-models/Muse-Glimmer-30B"
TRAINING_CONFIG = REPO_ROOT / "examples/grpo/environmental/signoff/muse-glimmer-30b-signoff-lora.yaml"
PROBE_SEED = 1
NUM_REQUESTS = 18
TEXT_LAYERS = 52
PROJECTIONS_PER_LAYER = 7
MIN_PARSED_FRACTION = 0.9
MAX_MEAN_ABS_GAP = 0.05
MAX_CHUNKED_GAP = 1e-2


def build_probe_requests(num_requests: int = NUM_REQUESTS) -> list[dict]:
    """Dev-split episode openings, rendered through SignOffEnvironment so they match what rollouts send."""
    env = SignOffEnvironment()
    tools = env.get_tools_schema()
    requests = []
    for scenario in build_scenarios("dev", PROBE_SEED, num_requests):
        row = to_dataset_row(scenario)
        ids, _ = env.reset([row["prompt"]], [{"scenario": row["scenario"]}])
        messages = to_conversation(serialize_trajectory(env.get_trajectories(ids)[0]))
        requests.append({"id": scenario["id"], "family": scenario["family"], "messages": messages, "tools": tools})
    return requests


def lora_target_counts(module_names: list[str], regex: str) -> dict[str, int]:
    """How many module names the regex matches in the text tower, the vision side, and anywhere else."""
    pattern = re.compile(regex)
    counts = {"text": 0, "vision": 0, "other": 0}
    for name in module_names:
        if not pattern.fullmatch(name):
            continue
        if ".language_model." in name:
            counts["text"] += 1
        elif "vision" in name:
            counts["vision"] += 1
        else:
            counts["other"] += 1
    return counts


def logprob_gap(reference: list[float], other: list[float]) -> dict[str, float]:
    """Per-token difference ``other - reference`` in nats: signed mean, mean magnitude and largest magnitude."""
    if len(reference) != len(other) or not reference:
        raise ValueError(f"cannot compare {len(reference)} log-probs with {len(other)}")
    diffs = [o - r for r, o in zip(reference, other, strict=True)]
    return {
        "tokens": len(diffs),
        "mean": statistics.fmean(diffs),
        "mean_abs": statistics.fmean(abs(d) for d in diffs),
        "max_abs": max(abs(d) for d in diffs),
    }


def parser_summary(probes: list[dict]) -> dict:
    by_strength: dict[str, list[dict]] = {}
    for probe in probes:
        by_strength.setdefault(probe["strength"], []).append(probe)
    summary = {
        "parsed_fraction": statistics.fmean(p["parsed"] for p in probes),
        "leaks": sum(bool(p["leaked_markup"]) for p in probes),
        "completion_tokens_by_strength": {
            strength: statistics.fmean(p["completion_tokens"] for p in group)
            for strength, group in sorted(by_strength.items())
        },
    }
    summary["pass"] = summary["parsed_fraction"] >= MIN_PARSED_FRACTION and summary["leaks"] == 0
    return summary


def _completion_logprobs(logits: torch.Tensor, ids: torch.Tensor, start: int) -> list[float]:
    logps = torch.log_softmax(logits[0, start - 1 : -1].float(), dim=-1)
    return logps.gather(-1, ids[0, start:, None]).squeeze(-1).tolist()


@torch.no_grad()
def score_probes(model, probes: list[dict]) -> dict:
    """The full forward and the chunked head path re-score each probe's sampled completion."""
    transform = resolve_head_transform(model)
    server, full, chunked = [], [], []
    for probe in (p for p in probes if "server_logprobs" in p):
        ids = torch.tensor([probe["token_ids"]], device=model.device)
        start = probe["completion_start"]
        full += _completion_logprobs(model(input_ids=ids, use_cache=False).logits, ids, start)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state  # what the chunked path reads
        chunked_logits = transform.project(model.get_output_embeddings(), hidden)
        chunked += _completion_logprobs(chunked_logits, ids, start)
        server += probe["server_logprobs"]
    parity, head = logprob_gap(server, full), logprob_gap(full, chunked)
    return {
        "parity": parity
        | {"pass": abs(parity["mean"]) <= MAX_MEAN_ABS_GAP and parity["mean_abs"] <= MAX_MEAN_ABS_GAP},
        "chunked_head": head | {"pass": head["max_abs"] <= MAX_CHUNKED_GAP},
    }


def trainer_report(probes: list[dict], model_path: str) -> dict:
    model = MuseGlimmerForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    regex = yaml.safe_load(TRAINING_CONFIG.read_text())["lora_target_modules"]
    names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    counts = lora_target_counts(names, regex)
    expected = TEXT_LAYERS * PROJECTIONS_PER_LAYER
    report = {
        "model": model_path,
        "parser": parser_summary(probes),
        **score_probes(model, probes),
        "lora_targets": counts | {"pass": counts == {"text": expected, "vision": 0, "other": 0}},
    }
    report["pass"] = all(section["pass"] for section in report.values() if isinstance(section, dict))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    requests = sub.add_parser("requests", help="Write the probe requests.")
    requests.add_argument("--output", required=True)
    requests.add_argument("--num_requests", type=int, default=NUM_REQUESTS)
    trainer = sub.add_parser("trainer", help="Score the server's probes and write the report.")
    trainer.add_argument("--probes", required=True)
    trainer.add_argument("--model", default=MODEL)
    trainer.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "requests":
        Path(args.output).write_text(json.dumps(build_probe_requests(args.num_requests)))
        print(json.dumps({"requests": args.num_requests, "output": args.output}))
        return
    report = trainer_report(json.loads(Path(args.probes).read_text()), args.model)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
