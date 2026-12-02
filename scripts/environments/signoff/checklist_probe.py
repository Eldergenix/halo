#!/usr/bin/env python
"""Check that the White Circle checklist the main run trains against flags its two semantic items on known
counterexamples and passes their controls, before any training pays for it.

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/signoff/checklist_probe.py \\
        --config examples/grpo/environmental/signoff/muse-glimmer-30b-signoff-lora.yaml

Reads the config's whitecircle term (environment, checklist ids, view) and scores each case of
halo/environments/tasks/signoff/checklist_cases.py with Halo's own scorer: one API request per case. Prints one JSON
line per case and exits 1 when any case misses (a counterexample unflagged, a control flagged, or no verdict).
"""

import argparse
import asyncio
import json
import sys

import yaml

from halo.environments.tasks.signoff.checklist_cases import CASES, build_case_sample, flagged_items, is_expected
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm

PLACEHOLDER = "REPLACE_WITH"
PROBE_FIELDS = (
    "name",
    "environment_id",
    "checklist",
    "view",
    "region",
    "request_timeout",
    "max_retries",
    "max_concurrency",
)


def read_whitecircle_term(config_path: str) -> WhiteCircleTerm:
    with open(config_path) as fh:
        config = yaml.safe_load(fh)
    (term,) = [r for r in config.get("rewards", []) if r.get("source") == "whitecircle"]
    if PLACEHOLDER in json.dumps(term):
        raise SystemExit(f"{config_path}: fill environment_id and checklist first (create-whitecircle-policies)")
    # What a request needs; weight and on_error shape training only.
    kwargs = {key: term[key] for key in PROBE_FIELDS if key in term}
    kwargs["checklist"] = tuple(kwargs.get("checklist", ()))
    kwargs["view"] = View(kwargs.get("view", "final"))
    kwargs["region"] = WhiteCircleRegion(kwargs.get("region", "us"))
    return WhiteCircleTerm(**kwargs)


async def probe(term: WhiteCircleTerm) -> list[dict]:
    scorer = WhiteCircleScorer(term)
    try:
        rows = []
        for case in CASES:
            result = await scorer.score_one(build_case_sample(case))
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
    p.add_argument("--config", required=True, help="Env-GRPO config whose whitecircle term to probe.")
    args = p.parse_args()
    rows = asyncio.run(probe(read_whitecircle_term(args.config)))
    for row in rows:
        sys.stdout.write(json.dumps(row) + "\n")
    if not all(row["ok"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
