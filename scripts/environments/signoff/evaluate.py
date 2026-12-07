#!/usr/bin/env python
"""Score one model on the SignOff eval set against an OpenAI-compatible endpoint, and print one JSON report.

    python scripts/environments/signoff/evaluate.py --model <served model> \\
        --base_url http://localhost:8000/v1 --seeds 0,1,2

Builds the eval items from the seeded generator, runs Halo's eval_env once per seed with the same sampling settings,
re-grades the saved trajectories and reports means with bootstrap intervals, pass^k and the held-out-phrasing split.
Halo's eval takes no sampling seed, so each seed is one independent sampling run. Outputs go outside the repository.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from halo.environments.tasks.signoff.environment import env_kwargs_args
from halo.environments.tasks.signoff.eval_summary import grade_saved_episode, read_saved_episodes, summarize_runs
from halo.environments.tasks.signoff.generator import SEALED_SEED, build_scenarios, to_dataset_row

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_SEED = 1
EVAL_ITEMS = 600
TEMPERATURE = 0.7
TOP_P = 0.95


def write_eval_rows(path: Path, num_items: int, split: str = "eval", seed: int = EVAL_SEED) -> None:
    with path.open("w") as fh:
        for scenario in build_scenarios(split, seed, num_items, unseal=seed == SEALED_SEED):
            fh.write(
                json.dumps(to_dataset_row(scenario) | {"id": scenario["id"], "family": scenario["family"]}) + "\n"
            )


def build_eval_env_command(args: argparse.Namespace, data_path: Path, trajectory_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "scripts.environments.inference.eval_env",
        "--env_type",
        "signoff",
        "--dataset",
        str(data_path),
        "--context_fields",
        "scenario",
        "--id_field",
        "id",
        "--group_by",
        "family",
        "--num_examples",
        "0",
        "--temperature",
        str(TEMPERATURE),
        "--top_p",
        str(TOP_P),
        "--base_url",
        args.base_url,
        "--model",
        args.model,
        "--max_workers",
        str(args.max_workers),
        "--save_trajectories",
        str(trajectory_path),
        *env_kwargs_args(args.reasoning_effort, turn_recovery=not args.no_turn_recovery),
    ]


def read_graded_episodes(trajectory_path: Path) -> list[dict]:
    return [grade_saved_episode(r) for r in read_saved_episodes(str(trajectory_path))]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="Model name the endpoint serves.")
    p.add_argument("--base_url", default="http://localhost:8000/v1", help="OpenAI-compatible base URL.")
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated run seeds; one sampling run each.")
    p.add_argument("--num_items", type=int, default=EVAL_ITEMS, help="Eval items (default: %(default)s).")
    p.add_argument(
        "--split",
        default="eval",
        choices=("eval", "dev", "fresh"),
        help="Items to score: eval for results, dev for model selection (the G1 bake-off), fresh for held-out checks.",
    )
    p.add_argument(
        "--sealed",
        action="store_true",
        help="Score the split under the sealed seed in place of the eval seed: the final check, on items nothing "
        "was selected or tuned on.",
    )
    p.add_argument("--max_workers", type=int, default=32, help="Concurrent episodes.")
    p.add_argument("--output_dir", default=None, help="Where to write data, trajectories and the report.")
    p.add_argument(
        "--reasoning_effort",
        default=None,
        choices=("low", "medium", "high"),
        help="Halo reasoning_effort level the chat template renders; the one the model trained with.",
    )
    p.add_argument(
        "--no_turn_recovery",
        action="store_true",
        help="End an episode at its first empty or cut-off turn, as the Ministral configs train: its chat template "
        "refuses the empty assistant turn a recovery sends back.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir or tempfile.mkdtemp(prefix="signoff-eval-"))
    out.mkdir(parents=True, exist_ok=True)
    data_path = out / "eval.jsonl"
    scenario_seed = SEALED_SEED if args.sealed else EVAL_SEED
    write_eval_rows(data_path, args.num_items, args.split, scenario_seed)
    runs = {}
    for seed in (int(s) for s in args.seeds.split(",")):
        trajectory_path = out / f"trajectories-seed{seed}.jsonl"
        subprocess.run(build_eval_env_command(args, data_path, trajectory_path), cwd=REPO_ROOT, check=True)
        runs[seed] = read_graded_episodes(trajectory_path)
    report = {"model": args.model, "split": args.split, "eval_seed": scenario_seed, "temperature": TEMPERATURE}
    report["top_p"] = TOP_P
    report["reasoning_effort"] = args.reasoning_effort
    report |= summarize_runs(runs)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
