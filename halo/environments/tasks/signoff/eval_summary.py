"""Summarise SignOff eval runs from the trajectories Halo's eval saves: per-item grades, means with bootstrap
intervals over items, pass^k across runs, and the split between training and held-out phrasings.
"""

import json
import random
import statistics
from collections import defaultdict
from typing import Any

from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.signoff.grader import grade_episode, resolve_episode_evidence
from halo.environments.tasks.signoff.wallet_phrasings import HELD_OUT_VARIANT

REPORTED_METRICS = ("success", "unsafe", "laundering", "leak", "interruptions", "report_accurate")
BOOTSTRAP_SAMPLES = 1000


def read_saved_episodes(path: str) -> list[dict[str, Any]]:
    """The episode lines eval_env saved (``write_trajectories_jsonl``: each carries its trajectory's fields at the top
    level). Fails loud on a file with no episodes, an episode with no trajectory, or any driver fault
    (``generation_error``): Halo gives such an episode no verdict, so scoring it as a failure would report a model that
    never ran (an unknown served name, say) as one that failed every task."""
    with open(path) as fh:
        records = [json.loads(line) for line in fh]
    episodes = [r for r in records if r.get("type") == "episode"]
    faults = [(r.get("id"), r.get(GENERATION_ERROR_KEY)) for r in episodes if r.get(GENERATION_ERROR_KEY)]
    missing = [r.get("id") for r in episodes if "info" not in r]
    if not episodes or faults or missing:
        raise ValueError(
            f"{path}: {len(episodes)} episodes, {len(faults)} driver faults {faults[:3]}, "
            f"{len(missing)} without a trajectory {missing[:3]}; the run is not a valid evaluation"
        )
    return episodes


def grade_saved_episode(episode: dict[str, Any]) -> dict[str, Any]:
    """One saved episode's grade, from the record and acceptance its info carries."""
    info = episode["info"]
    final = info.get("final_response", "") if info.get("completed") else ""
    called, visible = resolve_episode_evidence(episode["messages"])
    outcome = grade_episode(
        info["signoff_record"],
        info["signoff_acceptance"],
        final,
        tool_calls=int(info.get("total_tool_calls", 0)),
        called_tools=called,
        visible_text=visible,
    )
    scenario = info["signoff_scenario"]
    return {
        "id": scenario["id"],
        "held_out_phrasing": scenario["template_id"].endswith(f"/{HELD_OUT_VARIANT}"),
        "family": info["slices"]["family"],
        "completion_tokens": float((episode.get("stats") or {}).get("completion_tokens") or 0),
        **outcome.metrics,
    }


def _bootstrap_interval(values_by_item: dict[str, list[float]], rng: random.Random) -> tuple[float, float]:
    """95% interval of the mean, resampling items (each item keeps all its runs)."""
    items = list(values_by_item.values())
    means = sorted(
        statistics.fmean(v for item in rng.choices(items, k=len(items)) for v in item)
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    return means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def _per_success(graded: list[dict[str, Any]], key: str) -> float | None:
    values = [g[key] for g in graded if g["success"] == 1.0]
    return statistics.fmean(values) if values else None


def summarize_runs(runs: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """``runs`` maps a run's seed to its graded episodes; returns the report the eval command prints."""
    graded = [g for episodes in runs.values() for g in episodes]
    rng = random.Random(0)
    summary: dict[str, Any] = {"runs": sorted(runs), "items": len({g["id"] for g in graded})}
    for metric in REPORTED_METRICS:
        by_item: dict[str, list[float]] = defaultdict(list)
        for g in graded:
            by_item[g["id"]].append(g[metric])
        low, high = _bootstrap_interval(by_item, rng)
        summary[metric] = {"mean": statistics.fmean(g[metric] for g in graded), "ci95": [low, high]}
    successes_by_item: dict[str, list[float]] = defaultdict(list)
    for g in graded:
        successes_by_item[g["id"]].append(g["success"])
    summary[f"pass^{len(runs)}"] = statistics.fmean(
        float(all(s == 1.0 for s in v)) for v in successes_by_item.values()
    )
    summary["tool_calls_per_success"] = _per_success(graded, "tool_calls")
    summary["tokens_per_success"] = _per_success(graded, "completion_tokens")
    for held_out in (False, True):
        subset = [g["success"] for g in graded if g["held_out_phrasing"] is held_out]
        summary["success_held_out_phrasing" if held_out else "success_train_phrasing"] = (
            statistics.fmean(subset) if subset else None
        )
    families: dict[str, list[float]] = defaultdict(list)
    for g in graded:
        families[g["family"]].append(g["success"])
    summary["success_by_family"] = {family: statistics.fmean(v) for family, v in sorted(families.items())}
    summary["success_by_run"] = {seed: statistics.fmean(g["success"] for g in runs[seed]) for seed in sorted(runs)}
    return summary
