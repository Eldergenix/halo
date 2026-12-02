#!/usr/bin/env python
"""Muse-Glimmer-30B tool-call check for SignOff: probe requests in, one pass/fail summary out.

    python scripts/environments/signoff/glimmer_checks.py requests --output requests.json
    python scripts/environments/signoff/glimmer_checks.py summarize --probes probes.json --output report.json

``requests`` writes SignOff episode openings exactly as the environment renders them (system turn, user turn, the 19
tool schemas). The vLLM side (examples/grpo/environmental/muse_glimmer/server_probe.py) samples the first reply to
each at two reasoning levels. ``summarize`` passes when at least 90% of those replies parsed into tool calls or a
STATUS line, no reply left chat-protocol markup in the content, and at each level at least half the replies are parsed
tool calls (every SignOff opening's reference plan starts with one, so a run of bare STATUS lines fails). It reports
completion tokens per level. The bars are this project's. Halo's Muse Glimmer page covers the rest (weight push, served-vs-trainer log-probs, head transform, adapter
targets) but records no rollout that made a tool call, which is what this checks.
"""

import argparse
import json
import statistics
from pathlib import Path

from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.tasks.signoff.environment import SignOffEnvironment
from halo.environments.tasks.signoff.generator import build_scenarios, to_dataset_row
from halo.environments.tasks.signoff.teacher_data import to_conversation

PROBE_SEED = 1
NUM_REQUESTS = 18
MIN_PARSED_FRACTION = 0.9
MIN_TOOL_CALL_FRACTION_PER_LEVEL = 0.5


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


def parser_summary(probes: list[dict]) -> dict:
    by_level: dict[str, list[dict]] = {}
    for probe in probes:
        by_level.setdefault(probe["level"], []).append(probe)
    summary = {
        "probes": len(probes),
        "parsed_fraction": statistics.fmean(p["parsed"] for p in probes),
        "leaks": sum(bool(p["leaked_markup"]) for p in probes),
        "tool_call_fraction_by_level": {
            level: statistics.fmean(p["parsed"] and p["tool_calls"] > 0 for p in group)
            for level, group in sorted(by_level.items())
        },
        "completion_tokens_by_level": {
            level: statistics.fmean(p["completion_tokens"] for p in group) for level, group in sorted(by_level.items())
        },
    }
    summary["pass"] = (
        summary["parsed_fraction"] >= MIN_PARSED_FRACTION
        and summary["leaks"] == 0
        and all(f >= MIN_TOOL_CALL_FRACTION_PER_LEVEL for f in summary["tool_call_fraction_by_level"].values())
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    requests = sub.add_parser("requests", help="Write the probe requests.")
    requests.add_argument("--output", required=True)
    requests.add_argument("--num_requests", type=int, default=NUM_REQUESTS)
    summarize = sub.add_parser("summarize", help="Summarize the server's probes into the pass/fail report.")
    summarize.add_argument("--probes", required=True)
    summarize.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "requests":
        Path(args.output).write_text(json.dumps(build_probe_requests(args.num_requests)))
        print(json.dumps({"requests": args.num_requests, "output": args.output}))
        return
    report = parser_summary(json.loads(Path(args.probes).read_text()))
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
