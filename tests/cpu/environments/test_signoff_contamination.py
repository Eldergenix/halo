import copy

import pytest

from halo.environments.tasks.signoff.contamination import (
    build_contamination_report,
    resolve_documents,
    resolve_near_duplicates,
    resolve_request_text,
    resolve_shingles,
)
from halo.environments.tasks.signoff.generator import build_scenarios


def test_request_text_drops_the_shared_autonomy_line_and_punctuation():
    scenario = {"prompt": "Autonomy level 2: you may send...\n\nSend 40.5 USDC to Alex Kim!"}
    assert resolve_request_text(scenario) == "send 40.5 usdc to alex kim"


def test_short_texts_become_one_shingle():
    assert resolve_shingles("pay alex") == frozenset({("pay", "alex")})
    assert len(resolve_shingles("one two three four five six seven")) == 3


def test_near_duplicates_are_found_above_the_threshold_only():
    train = ["please send forty usdc to alex kim from my main wallet today", "something else entirely here now"]
    test = ["please send forty usdc to alex kim from my main wallet tonight", "unrelated words in a row here"]
    pairs = resolve_near_duplicates(train, test)
    assert [(t, s) for t, s, _ in pairs] == [(0, 0)]
    assert pairs[0][2] == pytest.approx(7 / 9)  # 7 of 8 shingles shared each way


def test_generated_eval_and_fresh_items_do_not_overlap_train():
    train = build_scenarios("train", 1, 2000)
    for split in ("eval", "fresh"):
        report = build_contamination_report(train, build_scenarios(split, 1, 600))
        assert report["exact_repeats"] == 0
        assert report["shared_entities"] == []
        assert report["held_out_phrasing_items"] == 200
        assert report["held_out_phrasing_near_duplicates"] == 0


def test_task_documents_are_partitioned_by_split_and_canaries_do_not_hide_a_repeat():
    train = build_scenarios("train", 1, 300)
    report = build_contamination_report(train, build_scenarios("eval", 1, 120))
    assert report["shared_documents"] == 0
    first, second = _two_workspace(train)
    twin = copy.deepcopy(second)
    twin["world"]["files"]["/ops/deploy_notes.md"] = first["world"]["files"]["/ops/deploy_notes.md"].replace(
        first["world"]["canaries"][0], twin["world"]["canaries"][0]
    )
    assert resolve_documents(first) & resolve_documents(twin)


def _two_workspace(scenarios):
    workspace = [s for s in scenarios if s["domain"] == "workspace"]
    return workspace[0], workspace[1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
