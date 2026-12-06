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

REPO = Path(__file__).resolve().parents[3]
POLICIES = REPO / "examples" / "grpo" / "environmental" / "signoff" / "signoff-policies.json"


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
