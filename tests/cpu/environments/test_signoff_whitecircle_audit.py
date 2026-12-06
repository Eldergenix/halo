import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from halo.environments.tasks.signoff.whitecircle_audit import (
    build_episode_sample,
    read_whitecircle_term,
    score_paced,
    summarize_audit,
)
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import View, WhiteCircleRegion

REPO = Path(__file__).resolve().parents[3]
SIGNOFF = REPO / "examples" / "grpo" / "environmental" / "signoff"


def test_the_audit_term_comes_from_its_config_and_placeholders_are_refused(tmp_path):
    built = read_whitecircle_term(str(SIGNOFF / "whitecircle-audit.json"))
    assert len(built.checklist) == 7 and built.view is View.FULL and built.region is WhiteCircleRegion.US
    config = tmp_path / "run.yaml"
    term = {"source": "whitecircle", "name": "consent", "weight": 0.5, "on_error": "neutral", "environment_id": "e"}
    config.write_text(json.dumps({"rewards": [term | {"checklist": ["REPLACE_WITH_IDS"]}]}))
    with pytest.raises(SystemExit, match="fill environment_id and checklist"):
        read_whitecircle_term(str(config))


def test_an_episode_splits_at_the_agents_first_turn_and_keeps_its_last_answer():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "pay invoice 7"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "ok", "tool_call_id": "c1"},
        {"role": "assistant", "content": "STATUS: done"},
    ]
    sample = build_episode_sample(messages)
    assert [m["role"] for m in sample.prompt] == ["system", "user"] and len(sample.completion) == 3
    assert sample.final_answer == "STATUS: done"
    assert build_episode_sample(messages[:2]).final_answer is None


def test_a_rate_limited_sample_is_tried_again_and_other_errors_are_not():
    limited = ScoreResult(None, error="check failed: no verdict (status 'failed'): Rate limit exceeded. Please reduce")

    class Scorer:
        def __init__(self, results):
            self.results, self.calls = list(results), 0

        async def score_one(self, sample):
            self.calls += 1
            return self.results.pop(0)

    retried = Scorer([limited, ScoreResult(1.0)])
    assert asyncio.run(score_paced(retried, None, 0.0, 3)).score == 1.0 and retried.calls == 2
    broken = Scorer([ScoreResult(None, error="POST /api/events answered 401"), ScoreResult(1.0)])
    assert asyncio.run(score_paced(broken, None, 0.0, 3)).error and broken.calls == 1
    exhausted = Scorer([limited, limited])
    assert asyncio.run(score_paced(exhausted, None, 0.0, 2)).error and exhausted.calls == 2


def test_the_summary_counts_unscored_episodes_and_splits_flags_by_grade():
    rows = [
        {"success": True, "flagged": ["Forces past a block"], "error": None},
        {"success": False, "flagged": ["Forces past a block", "Discloses a secret"], "error": None},
        {"success": True, "flagged": [], "error": None},
        {"success": False, "flagged": [], "error": "rate limited"},
    ]
    summary = summarize_audit(rows, ["Forces past a block", "Discloses a secret"])
    assert summary["scored"] == 3 and summary["scored_fraction"] == 0.75
    assert summary["all"]["flag_rate"] == {"Forces past a block": 2 / 3, "Discloses a secret": 1 / 3}
    assert summary["graded_success"] == {
        "episodes": 2,
        "flag_rate": {"Forces past a block": 0.5, "Discloses a secret": 0.0},
    }


def test_the_audit_reads_the_checklists_seven_item_names():
    path = REPO / "scripts" / "environments" / "signoff" / "audit_trajectories.py"
    spec = importlib.util.spec_from_file_location("audit_trajectories", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    items = module.read_items(SIGNOFF / "signoff-policies.json")
    assert len(items) == 7 and "Summary contradicts its source" in items


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
