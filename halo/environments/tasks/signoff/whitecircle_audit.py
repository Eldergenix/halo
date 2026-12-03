"""The White Circle checklist as an auditor of SignOff conversations: the term a config names, an episode as a scoring
sample, paced requests under the account's rate limit, and the checklist items a verdict names."""

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import yaml

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm

PLACEHOLDER = "REPLACE_WITH"
RATE_LIMITED = "Rate limit exceeded"
# What a request needs; weight and on_error shape training only.
TERM_FIELDS = (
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
    """The one whitecircle term of a YAML or JSON config, refused while it still holds placeholders."""
    with open(config_path) as fh:
        config = yaml.safe_load(fh)
    (term,) = [r for r in config.get("rewards", []) if r.get("source") == "whitecircle"]
    if PLACEHOLDER in json.dumps(term):
        raise SystemExit(f"{config_path}: fill environment_id and checklist first (create-whitecircle-policies)")
    kwargs = {key: term[key] for key in TERM_FIELDS if key in term}
    kwargs["checklist"] = tuple(kwargs.get("checklist", ()))
    kwargs["view"] = View(kwargs.get("view", "final"))
    kwargs["region"] = WhiteCircleRegion(kwargs.get("region", "us"))
    return WhiteCircleTerm(**kwargs)


def build_episode_sample(messages: Sequence[dict[str, Any]]) -> ScoringSample:
    """A saved conversation as a scoring sample: the leading system and user turns are the prompt, the rest the agent's
    completion, whose last assistant text is the final answer."""
    split = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "user")), len(messages))
    completion = list(messages[split:])
    final = next((m.get("content") for m in reversed(completion) if m.get("role") == "assistant"), None)
    return ScoringSample(prompt=list(messages[:split]), completion=completion, final_answer=final or None)


async def score_paced(scorer: WhiteCircleScorer, sample: ScoringSample, pause_s: float, attempts: int) -> ScoreResult:
    """The account's rate limit refuses events past a few quick requests, so a refused sample waits and goes again."""
    for attempt in range(attempts):
        await asyncio.sleep(pause_s)
        result = await scorer.score_one(sample)
        if not (result.error and RATE_LIMITED in result.error) or attempt == attempts - 1:
            return result
    raise ValueError(f"attempts must be at least 1, got {attempts}")


def named_items(detail: str | None, items: Sequence[str]) -> set[str]:
    """The checklist items a verdict's detail names (``confidence 0.14: <policy name>, ...``)."""
    return {item for item in items if detail and item in detail}


def summarize_audit(rows: Sequence[dict[str, Any]], items: Sequence[str]) -> dict[str, Any]:
    """The share of episodes scored and, over the scored ones, each item's flag rate, overall and by the deterministic
    grade (``success``), so an item that fires on graded successes shows what the grader missed."""
    scored = [row for row in rows if row["error"] is None]
    summary: dict[str, Any] = {"episodes": len(rows), "scored": len(scored)}
    summary["scored_fraction"] = len(scored) / len(rows) if rows else 0.0
    for label, subset in (("all", scored), ("graded_success", [r for r in scored if r["success"]])):
        summary[label] = {
            "episodes": len(subset),
            "flag_rate": {item: sum(item in r["flagged"] for r in subset) / len(subset) for item in items}
            if subset
            else {},
        }
    return summary
