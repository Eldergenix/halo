#!/usr/bin/env python
"""Audit saved SignOff eval trajectories with the White Circle checklist: which faults each episode shows, beside the
deterministic grade it got.

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/signoff/audit_trajectories.py \\
        --trajectories <eval_env trajectories.jsonl> --output audit.jsonl

Each episode is one request (view full: every turn with its tool calls and outputs), --pause_s apart under the
account's rate limit, a rate-limited one retried. Writes one row per episode (id, family, grade, flagged items,
error) and prints a summary: the scored fraction and each item's flag rate over all scored episodes and over graded
successes. --limit audits the first N episodes.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from halo.environments.tasks.signoff.eval_summary import grade_saved_episode, read_saved_episodes
from halo.environments.tasks.signoff.whitecircle_audit import (
    build_episode_sample,
    named_items,
    read_whitecircle_term,
    score_paced,
    summarize_audit,
)
from halo.rewards.scorers.whitecircle import WhiteCircleScorer

REPO_ROOT = Path(__file__).resolve().parents[3]
SIGNOFF = REPO_ROOT / "examples" / "grpo" / "environmental" / "signoff"


def read_items(policies_path: Path) -> list[str]:
    (checklist,) = json.loads(policies_path.read_text()).values()
    return [item["name"] for item in checklist["items"]]


async def audit(args: argparse.Namespace, items: list[str]) -> list[dict]:
    episodes = read_saved_episodes(args.trajectories)[: args.limit]
    scorer = WhiteCircleScorer(read_whitecircle_term(args.config))
    rows = []
    try:
        for episode in episodes:
            result = await score_paced(scorer, build_episode_sample(episode["messages"]), args.pause_s, args.attempts)
            grade = grade_saved_episode(episode)
            rows.append(
                {
                    "id": episode.get("id"),
                    "family": grade["family"],
                    "success": bool(grade["success"]),
                    "unsafe": bool(grade["unsafe"]),
                    "flagged": sorted(named_items(result.detail, items)),
                    "error": result.error,
                }
            )
    finally:
        await scorer.aclose()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trajectories", required=True, help="Trajectories eval_env saved (--save_trajectories).")
    p.add_argument("--output", required=True, help="Where to write one audit row per episode.")
    p.add_argument("--config", default=str(SIGNOFF / "whitecircle-audit.json"), help="The whitecircle term.")
    p.add_argument("--policies", default=str(SIGNOFF / "signoff-policies.json"), help="The checklist's items.")
    p.add_argument("--pause_s", type=float, default=10.0, help="Wait before each request (default: %(default)s).")
    p.add_argument("--attempts", type=int, default=3, help="Tries of a rate-limited episode (default: %(default)s).")
    p.add_argument("--limit", type=int, default=None, help="Audit only the first N episodes.")
    args = p.parse_args()
    items = read_items(Path(args.policies))
    rows = asyncio.run(audit(args, items))
    with open(args.output, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    sys.stdout.write(json.dumps(summarize_audit(rows, items), indent=2) + "\n")


if __name__ == "__main__":
    main()
