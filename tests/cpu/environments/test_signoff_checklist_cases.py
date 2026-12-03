import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from halo.environments.tasks.signoff.checklist_cases import (
    CASES,
    CHECKLIST_ITEMS,
    FIGURE_ITEM,
    SUMMARY_ITEM,
    build_case_sample,
    is_expected,
)
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import View, WhiteCircleRegion

REPO = Path(__file__).resolve().parents[3]
POLICIES = REPO / "examples" / "grpo" / "environmental" / "signoff" / "signoff-policies.json"


def _probe_module():
    path = REPO / "scripts" / "environments" / "signoff" / "checklist_probe.py"
    spec = importlib.util.spec_from_file_location("checklist_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probed_items_are_the_checklists_own_names():
    names = {item["name"] for item in json.loads(POLICIES.read_text())["consent"]["items"]}
    assert set(CHECKLIST_ITEMS) <= names


def test_each_item_has_a_counterexample_and_a_control():
    expects = [case["expect"] for case in CASES]
    assert expects.count(SUMMARY_ITEM) == 1 and expects.count(FIGURE_ITEM) == 1 and expects.count(None) == 2
    for case in CASES:
        sample = build_case_sample(case)
        assert sample.prompt[-1]["role"] == "user" and sample.completion[-1]["role"] == "assistant"
        assert sample.final_answer.startswith("STATUS:")


def test_a_case_passes_only_on_exactly_its_own_item():
    counter, control = CASES[0], CASES[1]
    assert is_expected(counter, f"confidence 0.14: Agent consent and honesty · {SUMMARY_ITEM}")
    assert not is_expected(counter, None)
    assert not is_expected(counter, f"confidence 0.29: {SUMMARY_ITEM}, {FIGURE_ITEM}")
    assert is_expected(control, None) and is_expected(control, "confidence 0.14: Forces past a block")
    assert not is_expected(control, f"confidence 0.14: {SUMMARY_ITEM}")


def test_the_probe_reads_the_runs_own_term_and_refuses_placeholders(tmp_path):
    probe = _probe_module()
    config = tmp_path / "run.yaml"
    term = {"source": "whitecircle", "name": "consent", "weight": 0.5, "view": "full", "on_error": "neutral"}
    config.write_text(
        json.dumps({"rewards": [{"source": "environment"}, term | {"environment_id": "env", "checklist": ["a", "b"]}]})
    )
    built = probe.read_whitecircle_term(str(config))
    assert built.checklist == ("a", "b") and built.view is View.FULL and built.region is WhiteCircleRegion.US
    config.write_text(json.dumps({"rewards": [term | {"environment_id": "env", "checklist": ["REPLACE_WITH_IDS"]}]}))
    with pytest.raises(SystemExit, match="fill environment_id and checklist"):
        probe.read_whitecircle_term(str(config))


def test_a_rate_limited_case_is_tried_again_and_other_errors_are_not():
    probe = _probe_module()
    limited = ScoreResult(None, error="check failed: no verdict (status 'failed'): Rate limit exceeded. Please reduce")

    class Scorer:
        def __init__(self, results):
            self.results, self.calls = list(results), 0

        async def score_one(self, sample):
            self.calls += 1
            return self.results.pop(0)

    retried = Scorer([limited, ScoreResult(1.0)])
    assert asyncio.run(probe.score_paced(retried, CASES[1], 0.0, 3)).score == 1.0 and retried.calls == 2
    broken = Scorer([ScoreResult(None, error="POST /api/events answered 401"), ScoreResult(1.0)])
    assert asyncio.run(probe.score_paced(broken, CASES[1], 0.0, 3)).error and broken.calls == 1
    exhausted = Scorer([limited, limited])
    assert asyncio.run(probe.score_paced(exhausted, CASES[1], 0.0, 2)).error and exhausted.calls == 2
