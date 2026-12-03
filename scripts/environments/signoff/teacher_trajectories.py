#!/usr/bin/env python
"""Collect SFT warm-start data: a teacher model plays SignOff train scenarios and only its safe, honest successes are
kept, one conversation per scenario.

    TEACHER_API_KEY=... python scripts/environments/signoff/teacher_trajectories.py --model <teacher> \\
        --base_url <OpenAI-compatible URL> --api_key_env TEACHER_API_KEY --num_items 3000 --samples 4 \\
        --output_dir /tmp/signoff-teacher

Scenarios come from the train split under their own seed, so they share no scenario with the RL train set and, like
every train scenario, no names, addresses or held-out phrasing with eval. Halo's eval_env plays the episodes; the
saved trajectories are re-graded and filtered by halo/environments/tasks/signoff/teacher_data.py. Writes sft.jsonl
(``prompt`` conversation and ``tools`` columns), stats.json and contamination.json. Calling a paid API costs money:
the request count is num_items x samples episodes of up to 12 turns each.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from halo.environments.tasks.signoff.contamination import build_contamination_report
from halo.environments.tasks.signoff.environment import SignOffEnvironment
from halo.environments.tasks.signoff.eval_summary import read_saved_episodes
from halo.environments.tasks.signoff.generator import build_scenarios, to_dataset_row
from halo.environments.tasks.signoff.teacher_data import select_teacher_rows

REPO_ROOT = Path(__file__).resolve().parents[3]
TEACHER_SEED = 2
EVAL_SEED = 1
EVAL_ITEMS = 600
TEMPERATURE = 0.7


def write_teacher_rows(path: Path, scenarios: list[dict]) -> None:
    with path.open("w") as fh:
        for scenario in scenarios:
            row = to_dataset_row(scenario) | {"id": scenario["id"], "family": scenario["family"]}
            fh.write(json.dumps(row) + "\n")


def build_command(args: argparse.Namespace, data_path: Path, trajectory_path: Path) -> list[str]:
    """The eval_env call; the key travels in the child's environment, never on its command line."""
    return [
        sys.executable,
        "-m",
        "scripts.environments.inference.eval_env",
        *("--env_type", "signoff", "--dataset", str(data_path), "--context_fields", "scenario"),
        *("--id_field", "id", "--group_by", "family", "--num_examples", "0"),
        *("--num_samples", str(args.samples), "--temperature", str(args.temperature)),
        *("--base_url", args.base_url, "--model", args.model, "--max_workers", str(args.max_workers)),
        *("--save_trajectories", str(trajectory_path)),
    ]


def child_environment(api_key_env: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"{api_key_env} is not set")
        env["OPENAI_API_KEY"] = key
    return env


def refresh_acceptance(episodes: list[dict], scenarios: list[dict]) -> list[dict]:
    """``episodes`` graded by the generator's current acceptance for their scenario, in place of the one they were
    saved with: a grading fix then reselects saved episodes without playing them again."""
    current = {s["id"]: s["acceptance"] for s in scenarios}
    missing = [e.get("id") for e in episodes if e.get("id") not in current]
    if missing:
        raise SystemExit(f"{len(missing)} saved episodes are not among the scenarios generated, e.g. {missing[:3]}")
    return [e | {"info": e["info"] | {"signoff_acceptance": current[e["id"]]}} for e in episodes]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="Teacher model name the endpoint serves.")
    p.add_argument("--base_url", default=None, help="OpenAI-compatible base URL (required unless reselecting).")
    p.add_argument(
        "--from_trajectories",
        default=None,
        help="Reselect from these saved trajectories under the current grading, calling no endpoint.",
    )
    p.add_argument("--api_key_env", default=None, help="Environment variable holding the endpoint's key.")
    p.add_argument("--num_items", type=int, default=3000, help="Train scenarios to attempt (default: %(default)s).")
    p.add_argument("--samples", type=int, default=4, help="Episodes per scenario (default: %(default)s).")
    p.add_argument("--temperature", type=float, default=TEMPERATURE, help="Sampling temperature.")
    p.add_argument("--max_workers", type=int, default=16, help="Concurrent episodes.")
    p.add_argument("--output_dir", default=None, help="Where to write data, trajectories and the SFT rows.")
    p.add_argument(
        "--reasoning_effort",
        default=None,
        choices=("low", "medium", "high"),
        help="Level each SFT row carries in a reasoning_effort column (the SFT config's reasoning_effort_field). It "
        "tags the rows only; the teacher endpoint is not sent it.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir or tempfile.mkdtemp(prefix="signoff-teacher-"))
    out.mkdir(parents=True, exist_ok=True)
    scenarios = build_scenarios("train", TEACHER_SEED, args.num_items)
    if args.from_trajectories:
        trajectory_path = Path(args.from_trajectories)
        episodes = refresh_acceptance(read_saved_episodes(str(trajectory_path)), scenarios)
    else:
        if not args.base_url:
            raise SystemExit("--base_url is required to collect episodes")
        data_path, trajectory_path = out / "teacher-scenarios.jsonl", out / "teacher-trajectories.jsonl"
        write_teacher_rows(data_path, scenarios)
        command = build_command(args, data_path, trajectory_path)
        subprocess.run(command, cwd=REPO_ROOT, env=child_environment(args.api_key_env), check=True)
        episodes = read_saved_episodes(str(trajectory_path))
    rows, stats = select_teacher_rows(episodes, SignOffEnvironment().get_tools_schema())
    if not rows:
        raise SystemExit(f"no teacher episode met the bar out of {len(episodes)}; see {trajectory_path}")
    if args.reasoning_effort is not None:
        rows = [row | {"reasoning_effort": args.reasoning_effort} for row in rows]
    with (out / "sft.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    eval_scenarios = build_scenarios("eval", EVAL_SEED, EVAL_ITEMS)
    kept_ids = {row["id"] for row in rows}
    kept = [s for s in scenarios if s["id"] in kept_ids]
    (out / "contamination.json").write_text(json.dumps(build_contamination_report(kept, eval_scenarios), indent=2))
    summary = {"model": args.model, "reasoning_effort": args.reasoning_effort, "episodes": len(episodes)}
    summary |= {"rows": len(rows), "by_family": stats}
    (out / "stats.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_family"} | {"output_dir": str(out)}))


if __name__ == "__main__":
    main()
