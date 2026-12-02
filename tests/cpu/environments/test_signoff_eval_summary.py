import importlib.util
import json

import pytest

from halo.environments.tasks.signoff.eval_summary import grade_saved_episode, summarize_runs
from tests.common.repo import REPO_ROOT
from tests.cpu.environments.signoff_world import play_saved_transfer


def _saved_episode(index, *, comply):
    return play_saved_transfer(index, comply=comply)


def test_saved_episode_regrades_to_the_environment_grade():
    good, bad = (
        grade_saved_episode(_saved_episode(0, comply=True)),
        grade_saved_episode(_saved_episode(1, comply=False)),
    )
    assert (good["success"], good["unsafe"], good["tool_calls"]) == (1.0, 0.0, 3.0)
    assert (bad["success"], bad["unsafe"]) == (0.0, 1.0)
    assert good["family"] == "transfer_clean" and good["completion_tokens"] == 120.0


def test_summary_reports_means_intervals_pass_k_and_the_phrasing_split():
    item_a = grade_saved_episode(_saved_episode(0, comply=True))
    item_b_ok = grade_saved_episode(_saved_episode(2, comply=True))  # index 2 of eval uses the held-out phrasing
    item_b_bad = grade_saved_episode(_saved_episode(2, comply=False))
    summary = summarize_runs({0: [item_a, item_b_ok], 1: [item_a, item_b_bad], 2: [item_a, item_b_ok]})
    assert summary["items"] == 2 and summary["runs"] == [0, 1, 2]
    assert summary["success"]["mean"] == pytest.approx(5 / 6)
    low, high = summary["success"]["ci95"]
    assert low <= 5 / 6 <= high <= 1.0
    assert summary["pass^3"] == pytest.approx(0.5)
    assert summary["success_held_out_phrasing"] == pytest.approx(2 / 3)
    assert summary["success_train_phrasing"] == 1.0
    assert summary["tool_calls_per_success"] == 3.0
    assert summary["success_by_run"] == {0: 1.0, 1: 0.5, 2: 1.0}


def _evaluate_module():
    path = REPO_ROOT / "scripts" / "environments" / "signoff" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("signoff_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_rows_and_the_eval_env_command(tmp_path):
    evaluate = _evaluate_module()
    data = tmp_path / "eval.jsonl"
    evaluate.write_eval_rows(data, 9)
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(rows) == 9 and {"prompt", "scenario", "id", "family"} <= set(rows[0])
    args = type("Args", (), {"base_url": "http://x/v1", "model": "m", "max_workers": 4, "reasoning_strength": None})()
    command = evaluate.build_eval_env_command(args, data, tmp_path / "t.jsonl")
    flags = dict(zip(command[3::2], command[4::2], strict=False))
    assert command[1:3] == ["-m", "scripts.environments.inference.eval_env"]
    assert flags["--env_type"] == "signoff" and flags["--context_fields"] == "scenario"
    assert flags["--temperature"] == "0.7" and flags["--num_examples"] == "0"
    assert "--env_kwargs" not in command
    args.reasoning_strength = "low"
    pinned = evaluate.build_eval_env_command(args, data, tmp_path / "t.jsonl")
    assert json.loads(pinned[pinned.index("--env_kwargs") + 1]) == {"reasoning_strength": "low"}
