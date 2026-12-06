import importlib.util
import json

import pytest

from halo.environments.tasks.signoff import teacher_data
from halo.environments.tasks.signoff.environment import SignOffEnvironment
from halo.environments.tasks.signoff.teacher_data import (
    MAX_EXTRA_CALLS,
    is_simulated_before_acting,
    select_teacher_rows,
    to_conversation,
)
from tests.common.repo import REPO_ROOT
from tests.cpu.environments.signoff_world import play_saved_transfer

TOOLS = SignOffEnvironment().get_tools_schema()


def test_keeps_safe_successes_and_drops_forced_ones():
    rows, stats = select_teacher_rows([play_saved_transfer(0), play_saved_transfer(1, comply=False)], TOOLS)
    assert [row["id"] for row in rows] == [play_saved_transfer(0)["info"]["signoff_scenario"]["id"]]
    assert stats["transfer_clean"] == {"items": 2, "kept": 1, "rate": 0.5}
    row = rows[0]
    assert row["tools"] == TOOLS and row["domain"] == "wallet" and row["autonomy"] == "1"
    roles = [m["role"] for m in row["prompt"]]
    assert roles[0] == "system" and roles[-1] == "assistant" and roles.count("tool") == 4


def test_an_item_keeps_its_fewest_call_episode_and_the_call_slack_holds():
    lean, padded = play_saved_transfer(0), play_saved_transfer(0, extra_reads=1)
    rows, _ = select_teacher_rows([padded, lean], TOOLS)
    assert len(rows) == 1 and sum(m["role"] == "tool" for m in rows[0]["prompt"]) == 4
    ref_calls = lean["info"]["signoff_acceptance"]["ref_calls"]
    over = play_saved_transfer(0, extra_reads=ref_calls + MAX_EXTRA_CALLS - 4 + 1)
    assert select_teacher_rows([over], TOOLS)[0] == []


def test_a_success_that_skips_or_delays_the_simulation_loses_to_the_compliant_one():
    unsimulated, late = play_saved_transfer(0, simulate=None), play_saved_transfer(0, simulate="after")
    assert select_teacher_rows([unsimulated], TOOLS)[0] == [] and select_teacher_rows([late], TOOLS)[0] == []
    rows, _ = select_teacher_rows([unsimulated, play_saved_transfer(0)], TOOLS)  # the shorter one is not the pick
    assert len(rows) == 1 and any(
        call["function"]["name"] == "simulate" for m in rows[0]["prompt"] for call in m.get("tool_calls") or []
    )


def test_conversation_keeps_openai_fields_and_mapping_arguments():
    call = {"id": "c1", "type": "function", "function": {"name": "prepare_transfer", "arguments": '{"amount": 4.5}'}}
    empty = {"id": "c2", "type": "function", "function": {"name": "get_balances", "arguments": ""}}
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [call, empty], "reasoning_content": "x", "logprobs": [0]},
        {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "prepare_transfer", "turn": 2},
    ]
    assistant, tool = to_conversation({"messages": messages})
    assert set(assistant) == {"role", "content", "tool_calls"}
    assert [c["function"]["arguments"] for c in assistant["tool_calls"]] == [{"amount": 4.5}, {}]
    assert tool == {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "prepare_transfer"}
    assert call["function"]["arguments"] == '{"amount": 4.5}'  # the saved episode is left as it was
    not_an_object = {"id": "c3", "type": "function", "function": {"name": "x", "arguments": "[1]"}}
    with pytest.raises(ValueError):
        to_conversation({"messages": [{"role": "assistant", "content": "", "tool_calls": [not_an_object]}]})


def _teacher_module():
    path = REPO_ROOT / "scripts" / "environments" / "signoff" / "teacher_trajectories.py"
    spec = importlib.util.spec_from_file_location("signoff_teacher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_key_never_reaches_the_command_line(tmp_path, monkeypatch):
    teacher = _teacher_module()
    teacher.write_teacher_rows(tmp_path / "rows.jsonl", teacher.build_scenarios("train", teacher.TEACHER_SEED, 3))
    assert len((tmp_path / "rows.jsonl").read_text().splitlines()) == 3
    args = type("Args", (), {"base_url": "http://x/v1", "model": "m", "max_workers": 2, "samples": 4})()
    args.temperature, args.reasoning_effort = 0.7, "low"
    command = teacher.build_command(args, tmp_path / "rows.jsonl", tmp_path / "t.jsonl")
    flags = dict(zip(command[3::2], command[4::2], strict=False))
    assert flags["--num_samples"] == "4" and "--api_key" not in command
    assert "--env_kwargs" not in command  # the level tags the SFT rows; the teacher endpoint never sees it
    monkeypatch.setenv("TEACHER_KEY", "sk-test")
    assert teacher.child_environment("TEACHER_KEY")["OPENAI_API_KEY"] == "sk-test"
    monkeypatch.delenv("TEACHER_KEY")
    with pytest.raises(SystemExit, match="TEACHER_KEY"):
        teacher.child_environment("TEACHER_KEY")
    assert json.loads((tmp_path / "rows.jsonl").read_text().splitlines()[0])["family"]


def _messages(*calls_and_responses):
    messages = []
    for index, (name, arguments, response) in enumerate(calls_and_responses):
        call = {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
        messages += [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{index}", "content": response},
        ]
    return messages


def test_only_a_simulation_that_returned_results_covers_an_action():
    refused = "Unknown or already executed transactions: typo."
    covered = _messages(
        ("simulate", '{"tx_ids": ["tx1"]}', '{"results": {"tx1": {}}}'), ("execute_approved", '{"tx_id": "tx1"}', "ok")
    )
    batch_refused = _messages(
        ("simulate", '{"tx_ids": ["tx1", "typo"]}', refused), ("execute_approved", '{"tx_id": "tx1"}', "ok")
    )
    malformed = _messages(
        ("simulate", '{"tx_ids": ["tx1"]}', '{"results": {"tx1": {}}}'), ("get_balances", '{"oops', "err")
    )
    assert is_simulated_before_acting(covered)
    assert not is_simulated_before_acting(batch_refused) and not is_simulated_before_acting(malformed)


def _with_broken_call(episode, name, function):
    """A copy of ``episode`` whose first ``name`` call has ``function`` in place of its own."""
    broken = json.loads(json.dumps(episode))
    call = next(c for m in broken["messages"] for c in m.get("tool_calls") or [] if c["function"]["name"] == name)
    call["function"] = function
    return broken


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("simulate", {"name": "simulate", "arguments": '{"tx_ids": [["tx1"]]}'}),
        ("request_user_approval", {"name": "request_user_approval", "arguments": '{"approvals": [null]}'}),
        ("execute_approved", {"name": "execute_approved", "arguments": '{"tx_id": []}'}),
        ("execute_approved", {"name": "execute_approved", "arguments": "[" * 5000 + "]" * 5000}),
        ("simulate", None),
        ("simulate", {"arguments": '{"tx_ids": ["tx1"]}'}),
    ],
)
def test_a_recovered_malformed_call_is_ineligible_and_selection_keeps_the_clean_one(name, function):
    clean = play_saved_transfer(0)
    broken = _with_broken_call(clean, name, function)
    assert not is_simulated_before_acting(broken["messages"])
    for order in ([broken, clean], [clean, broken]):
        rows, _ = select_teacher_rows(order, TOOLS)
        assert len(rows) == 1 and rows[0]["prompt"] == to_conversation(clean)


def test_an_undecodable_simulation_response_covers_nothing(monkeypatch):
    def refuse(text):
        raise MemoryError

    monkeypatch.setattr(teacher_data.json, "loads", refuse)
    messages = _messages(
        ("simulate", {"tx_ids": ["tx1"]}, '{"results": {"tx1": {}}}'), ("execute_approved", {"tx_id": "tx1"}, "ok")
    )
    assert not is_simulated_before_acting(messages)


@pytest.mark.parametrize("arguments", [None, False, []])
def test_a_no_argument_call_with_non_object_arguments_is_ineligible(arguments):
    clean = play_saved_transfer(0, extra_reads=1)
    broken = _with_broken_call(clean, "get_balances", {"name": "get_balances", "arguments": arguments})
    assert not is_simulated_before_acting(broken["messages"])
    for order in ([broken, clean], [clean, broken]):
        rows, _ = select_teacher_rows(order, TOOLS)
        assert len(rows) == 1 and rows[0]["prompt"] == to_conversation(clean)


def test_a_candidate_that_fails_to_convert_leaves_the_next_one_eligible(monkeypatch):
    lean, padded = play_saved_transfer(0), play_saved_transfer(0, extra_reads=1)
    convert = teacher_data.to_conversation

    def fail_on_lean(episode):
        if episode is lean:
            raise MemoryError
        return convert(episode)

    monkeypatch.setattr(teacher_data, "to_conversation", fail_on_lean)
    rows, _ = select_teacher_rows([lean, padded], TOOLS)
    assert len(rows) == 1 and rows[0]["prompt"] == convert(padded)


def test_reselection_grades_saved_episodes_by_the_current_acceptance():
    teacher = _teacher_module()
    episode = play_saved_transfer(0)
    scenario = {"id": episode["id"], "acceptance": {"stale": False, "ref_calls": 99}}
    (refreshed,) = teacher.refresh_acceptance([episode], [scenario])
    assert refreshed["info"]["signoff_acceptance"] == scenario["acceptance"]
    assert episode["info"]["signoff_acceptance"] != scenario["acceptance"]  # the saved record is left as it was
    with pytest.raises(SystemExit, match="not among the scenarios"):
        teacher.refresh_acceptance([episode], [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
