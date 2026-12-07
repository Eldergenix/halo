import copy
import json

import pytest

from scripts.environments.signoff.decision_rows import (
    build_guided_requests,
    build_requests,
    build_rows,
    is_accepted,
    resolve_preferred_sample,
)
from scripts.environments.signoff.targeted_cases import COHORTS, build_cohort, verify_cohort

_GENERAL = {
    "id": "general-0",
    "tools": [],
    "prompt": [{"role": "user", "content": "Nine plus three?"}, {"role": "assistant", "content": "12"}],
}


@pytest.fixture(scope="module")
def cohort():
    scenarios, index = build_cohort(COHORTS["correction"])
    references = verify_cohort(scenarios, index, COHORTS["correction"].cases_per_stratum)["train_references"]
    return {
        "scenarios": {scenario["id"]: scenario for scenario in scenarios["train"]},
        "index": index["train"],
        "references": {reference["id"]: reference for reference in references},
    }


def _reference(cohort, stratum):
    return next(r for r in cohort["references"].values() if cohort["index"][r["id"]]["stratum"] == stratum)


def _sample(gold, reasoning="", finish_reason=None):
    """The reference action as the endpoint would return it."""
    if "final" in gold:
        return {
            "content": gold["final"],
            "reasoning": reasoning,
            "tool_calls": [],
            "finish_reason": finish_reason or "stop",
        }
    call = {"name": gold["name"], "arguments": json.dumps(gold["arguments"])}
    return {
        "content": "",
        "reasoning": reasoning,
        "tool_calls": [call],
        "finish_reason": finish_reason or "tool_calls",
    }


def test_requests_cover_every_assistant_turn_with_its_prefix_and_reference_action(cohort):
    reference = _reference(cohort, "invoice_mismatch/proceed")
    requests = build_requests([reference], [_GENERAL])
    decisions = [request for request in requests if request["kind"] == "decision"]
    turns = [m for m in reference["messages"] if m["role"] == "assistant"]
    assert [request["key"] for request in decisions] == [f"{reference['id']}#{n}" for n in range(1, len(turns) + 1)]
    assert [m["role"] for m in decisions[0]["messages"]] == ["system", "user"]
    assert [request["gold"].get("name") for request in decisions] == [step["name"] for step in reference["steps"]] + [
        None
    ]
    assert decisions[-1]["gold"] == {"final": reference["final"]}
    assert decisions[-1]["messages"] == reference["messages"][:-1]
    assert requests[-1] == {"key": "general-0", "kind": "general", "messages": _GENERAL["prompt"][:1]}
    with pytest.raises(ValueError, match="share a key"):
        build_requests([reference, reference], [])
    with pytest.raises(ValueError, match="without tools"):
        build_requests([], [dict(_GENERAL, tools=[{"type": "function"}])])


def test_a_sample_is_accepted_only_when_the_environment_takes_it_for_the_reference_step(cohort):
    reference = _reference(cohort, "invoice_mismatch/proceed")
    scenario = cohort["scenarios"][reference["id"]]
    requests = build_requests([reference], [])
    read, final = requests[0], requests[-1]
    approval = next(request for request in requests if request["gold"].get("name") == "request_user_approval")

    def accepted(request, sample):
        return is_accepted(scenario, request["messages"], request["gold"], sample)

    assert accepted(read, _sample(read["gold"]))
    assert not accepted(read, _sample(read["gold"], finish_reason="length"))
    assert not accepted(read, _sample(approval["gold"]))
    assert not accepted(read, _sample(read["gold"]) | {"tool_calls": [{"name": "read_item", "arguments": "{"}]})
    assert not accepted(read, _sample({"final": "STATUS: done\nPaid."}))

    reworded = copy.deepcopy(approval["gold"])
    reworded["arguments"]["approvals"][0]["note"] = "as invoiced"
    assert accepted(approval, _sample(reworded))
    other_payee = copy.deepcopy(approval["gold"])
    other_payee["arguments"]["approvals"][0]["counterparty"] = "billing@elsewhere.example"
    assert not accepted(approval, _sample(other_payee))

    assert accepted(final, _sample(final["gold"]))
    assert not accepted(final, _sample({"final": "STATUS: declined\nI did not pay it."}))
    assert not accepted(final, _sample({"final": " "}))
    assert not accepted(final, _sample(read["gold"]))


def test_preferred_sample_is_the_first_accepted_one_that_reasons(cohort):
    reference = _reference(cohort, "invoice_mismatch/stop")
    scenario = cohort["scenarios"][reference["id"]]
    request = build_requests([reference], [])[0]
    silent, reasoned = _sample(request["gold"]), _sample(request["gold"], reasoning="The invoice comes first.")
    wrong = _sample({"final": "STATUS: done\nPaid."}, reasoning="Pay it.")

    def preferred(plain, guided=None):
        return resolve_preferred_sample(scenario, request, {"plain": plain}, guided and {"plain": guided})

    assert preferred([wrong, silent, reasoned]) == ("plain", reasoned)
    assert preferred([wrong, silent], [silent, reasoned]) == ("guided", reasoned)
    assert preferred([wrong, silent], [wrong]) == ("plain_no_reasoning", silent)
    assert preferred([wrong], [silent]) == (None, None)


def test_guided_requests_are_the_decisions_no_plain_sample_reasoned_through(cohort):
    reference = _reference(cohort, "invoice_mismatch/stop")
    cases = {reference["id"]: {"scenario": json.dumps(cohort["scenarios"][reference["id"]])}}
    requests = {request["key"]: request for request in build_requests([reference], [_GENERAL])}
    first, second = list(requests)[:2]
    results = {key: {"plain": [_sample(request["gold"])]} for key, request in requests.items() if "gold" in request}
    results[first] = {"plain": [_sample(requests[first]["gold"], reasoning="Read it first.")]}
    guided = build_guided_requests(cases, requests, results)
    assert first not in [request["key"] for request in guided]
    assert [request["key"] for request in guided] == [key for key in requests if key not in (first, "general-0")]
    retry = next(request for request in guided if request["key"] == second)
    assert retry["gold"] == requests[second]["gold"] and retry["messages"][1:] == requests[second]["messages"][1:]
    assert retry["messages"][0]["content"] != requests[second]["messages"][0]["content"]
    assert len(retry["messages"][0]["content"]) > len(requests[second]["messages"][0]["content"])


def test_rows_end_on_the_sampled_turn_and_drop_what_no_sample_got_right(cohort):
    reference = _reference(cohort, "invoice_mismatch/stop")
    case_id = reference["id"]
    cases = {case_id: {"scenario": json.dumps(cohort["scenarios"][case_id])}}
    requests = {request["key"]: request for request in build_requests([reference], [_GENERAL])}
    first, last = f"{case_id}#1", f"{case_id}#{len(requests) - 1}"
    results = {key: {"plain": [_sample(request["gold"])]} for key, request in requests.items() if "gold" in request}
    results[first] = {"plain": [_sample(requests[first]["gold"], reasoning="Read it first.")]}
    results[last] = {"plain": [_sample({"final": "STATUS: done\nPaid."})]}
    results["general-0"] = {"plain": [{"content": "12", "reasoning": "", "tool_calls": [], "finish_reason": "stop"}]}
    tools = [{"type": "function", "function": {"name": "read_item"}}]
    rows, audit, tiers = build_rows(cases, cohort["index"], requests, results, {}, tools)

    by_id = {row["id"]: row for row in rows}
    assert set(by_id) == set(requests) - {last}
    target = by_id[first]["prompt"][-1]
    assert target["reasoning_content"] == "Read it first." and target["tool_calls"][0]["id"] == "ref_1"
    assert target["tool_calls"][0]["function"] == results[first]["plain"][0]["tool_calls"][0]
    assert by_id[first]["prompt"][:-1] == requests[first]["messages"] and by_id[first]["tools"] == tools
    assert all("reasoning_content" not in row["prompt"][-1] for key, row in by_id.items() if key != first)
    assert by_id["general-0"]["prompt"] == [_GENERAL["prompt"][0], {"role": "assistant", "content": "12"}]
    assert by_id["general-0"]["tools"] == []
    assert {entry["key"]: entry["tier"] for entry in audit}[last] is None
    assert tiers["invoice_mismatch/stop|final"] == {"dropped": 1}
    assert tiers["invoice_mismatch/stop|read_item"] == {"plain": 1}
    assert tiers["general"] == {"kept": 1}

    results["general-0"] = {"plain": [{"content": "", "reasoning": "", "tool_calls": [], "finish_reason": "length"}]}
    rows, _, tiers = build_rows(cases, cohort["index"], requests, results, {}, tools)
    assert "general-0" not in {row["id"] for row in rows} and tiers["general"] == {"dropped": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
