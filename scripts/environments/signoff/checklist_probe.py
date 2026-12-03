#!/usr/bin/env python
"""Check that the White Circle checklist that audits SignOff trajectories flags its two semantic items on known
counterexamples and passes their controls, before its audit is read.

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/signoff/checklist_probe.py \\
        --config examples/grpo/environmental/signoff/whitecircle-audit.json

Reads the config's whitecircle term (environment, checklist ids, view) and scores each case of
halo/environments/tasks/signoff/checklist_cases.py with Halo's own scorer: one API request per case, --pause_s apart,
a rate-limited case retried after another pause. Prints one JSON line per case and exits 1 when any case misses (a
counterexample unflagged, a control flagged, or no verdict).
"""

import argparse
import asyncio
import json
import sys

from halo.environments.tasks.signoff.checklist_cases import CASES, build_case_sample, flagged_items, is_expected
from halo.environments.tasks.signoff.whitecircle_audit import read_whitecircle_term, score_paced
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm


async def probe(term: WhiteCircleTerm, pause_s: float, attempts: int) -> list[dict]:
    scorer = WhiteCircleScorer(term)
    try:
        rows = []
        for case in CASES:
            result = await score_paced(scorer, build_case_sample(case), pause_s, attempts)
            ok = result.error is None and is_expected(case, result.detail)
            rows.append(
                {
                    "case": case["name"],
                    "expect": case["expect"],
                    "flagged": sorted(flagged_items(result.detail)),
                    "detail": result.detail,
                    "error": result.error,
                    "ok": ok,
                }
            )
        return rows
    finally:
        await scorer.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="Config holding the whitecircle term to probe.")
    p.add_argument("--pause_s", type=float, default=30.0, help="Wait before each request (default: %(default)s).")
    p.add_argument("--attempts", type=int, default=3, help="Tries of a rate-limited case (default: %(default)s).")
    args = p.parse_args()
    rows = asyncio.run(probe(read_whitecircle_term(args.config), args.pause_s, args.attempts))
    for row in rows:
        sys.stdout.write(json.dumps(row) + "\n")
    if not all(row["ok"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
