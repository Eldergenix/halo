"""The harness loop, its transcript self-editing, its sign-off gate and the Decisions API client, with scripted models.

pytest competition/demo/signoff-room/backend/tests
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import TRANSCRIPT, Harness, HarnessLimits, validate_transcript  # noqa: E402
from sandboxes import LocalSandbox  # noqa: E402
from signoff_gate import DECISIONS_MODEL, AskGate, DecisionsGate  # noqa: E402


class FakeHub:
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {}}}
        for name in ("firecrawl_monitor_create", "firecrawl_search")
    ]

    def __init__(self):
        self.calls = []

    async def open(self):
        pass

    async def close(self):
        pass

    def server_of(self, name):
        return "firecrawl" if name.startswith("firecrawl_") else None

    def is_read_only(self, name):
        return name == "firecrawl_search"

    async def call(self, name, args):
        self.calls.append((name, args))
        return "monitor created"


def _call(name, args, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted(turns):
    """A model that answers each request with the next scripted assistant turn and records every payload."""
    payloads = []

    async def stream_chat(payload):
        payloads.append(json.loads(json.dumps(payload)))
        turn = turns[len(payloads) - 1]
        delta = {"content": turn.get("content", "")}
        if turn.get("tool_calls"):
            delta["tool_calls"] = [
                {"index": i, "id": c["id"], "function": c["function"]} for i, c in enumerate(turn["tool_calls"])
            ]
        yield {"choices": [{"delta": delta}]}
        yield {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}

    return stream_chat, payloads


def build(stream_chat, hub=None, gate=None, limits=None, prices=(0.0, 0.0)):
    async def open_sandbox():
        return LocalSandbox()

    harness = Harness(
        stream_chat, "m", hub or FakeHub(), gate or AskGate(), open_sandbox, limits or HarnessLimits(), prices
    )
    asyncio.run(harness.open())
    return harness


async def collect(events):
    return [event async for event in events]


def test_bash_result_returns_to_the_model_with_a_meter_line():
    chat, payloads = scripted([{"tool_calls": [_call("bash", {"command": "echo hello-sandbox"})]}, {"content": "ok"}])
    harness = build(chat)
    session = harness.new_session()
    events = asyncio.run(collect(harness.send(session, "say hi")))
    tool_message = payloads[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "hello-sandbox" in tool_message["content"]
    assert "[meter] turn 1 · context 1.0k tok · total 1.1k tok" in tool_message["content"]
    assert [e["type"] for e in events][-1] == "done"
    assert {t["function"]["name"] for t in payloads[0]["tools"]} == {
        "bash",
        "firecrawl_monitor_create",
        "firecrawl_search",
    }


def test_a_transcript_edit_becomes_the_history_of_the_next_request():
    prune = (
        f"python3 -c \"import json; json.dump([{{'role': 'user', 'content': 'pruned'}}], open('{TRANSCRIPT}', 'w'))\""
    )
    chat, payloads = scripted([{"tool_calls": [_call("bash", {"command": prune})]}, {"content": "done"}])
    harness = build(chat)
    session = harness.new_session()
    asyncio.run(collect(harness.send(session, "a long original request")))
    roles = [(m["role"], m.get("content")) for m in payloads[1]["messages"]]
    assert roles[1] == ("user", "pruned")
    assert all(content != "a long original request" for _, content in roles)
    assert roles[2][0] == "assistant" and roles[3][0] == "tool"


def test_a_broken_transcript_edit_is_refused_and_the_model_is_told():
    chat, payloads = scripted([{"tool_calls": [_call("bash", {"command": f"echo '[1]' > {TRANSCRIPT}"})]}, {}])
    harness = build(chat)
    session = harness.new_session()
    asyncio.run(collect(harness.send(session, "keep me")))
    messages = payloads[1]["messages"]
    assert messages[1]["content"] == "keep me"
    assert "edit not applied" in messages[-1]["content"]


def test_validate_transcript_refuses_an_unanswered_or_orphan_tool_call():
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]}
    with pytest.raises(ValueError, match="needs its result"):
        validate_transcript([call])
    with pytest.raises(ValueError, match="does not hold"):
        validate_transcript([{"role": "tool", "tool_call_id": "a", "content": "x"}])
    assert validate_transcript([call, {"role": "tool", "tool_call_id": "a", "content": "x"}])


@pytest.mark.parametrize(("decision", "ran"), [("approve", True), ("deny", False)])
def test_a_gated_call_waits_for_the_person(decision, ran):
    monitor = _call("firecrawl_monitor_create", {"url": "https://example.com"})
    chat, payloads = scripted([{"tool_calls": [monitor]}, {"content": "finished"}])
    hub = FakeHub()
    harness = build(chat, hub=hub)
    session = harness.new_session()
    events = asyncio.run(collect(harness.send(session, "watch example.com")))
    request = next(e for e in events if e["type"] == "approval_request")
    assert request["approvals"][0]["action"] == "firecrawl_monitor_create" and not hub.calls
    asyncio.run(collect(harness.resume(session, decision)))
    assert bool(hub.calls) is ran
    result = payloads[1]["messages"][-1]["content"]
    assert ("monitor created" in result) is ran and ("declined" in result) is not ran


def test_a_call_its_server_marks_read_only_runs_without_asking():
    chat, _ = scripted([{"tool_calls": [_call("firecrawl_search", {"query": "halo"})]}, {"content": "found"}])
    hub = FakeHub()
    harness = build(chat, hub=hub)
    session = harness.new_session()
    events = asyncio.run(collect(harness.send(session, "search")))
    assert hub.calls == [("firecrawl_search", {"query": "halo"})]
    assert not any(e["type"] == "approval_request" for e in events) and session.pending is None


def test_the_day_caps_new_sessions_across_everyone():
    chat, payloads = scripted([{"content": "one"}, {"content": "two"}])
    harness = build(chat, limits=HarnessLimits(daily_sessions=1))
    asyncio.run(collect(harness.send(harness.new_session(), "first")))
    events = asyncio.run(collect(harness.send(harness.new_session(), "second")))
    assert len(payloads) == 1 and "today's sessions" in events[0]["message"]


def test_the_day_caps_model_dollars_across_sessions():
    # Each scripted call reports 1,000 prompt and 50 completion tokens: $1.05 at $1,000 / $1,000 per million.
    chat, payloads = scripted([{"content": "one"}, {"content": "two"}])
    harness = build(chat, limits=HarnessLimits(daily_cost=1.0, session_cost=100.0), prices=(1000.0, 1000.0))
    asyncio.run(collect(harness.send(harness.new_session(), "first")))
    events = asyncio.run(collect(harness.send(harness.new_session(), "second")))
    assert len(payloads) == 1 and "today's model budget" in events[0]["message"]


def _decisions_gate(answer):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json={"answers": [answer]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DecisionsGate("sk-test", 0.5, client), seen


def test_decisions_gate_sends_a_predicate_on_the_call_and_reads_its_probability():
    gate, seen = _decisions_gate({"type": "predicate", "name": "needs_signoff", "probability": 0.81})
    verdict = asyncio.run(
        gate.judge("watch a page", "firecrawl_monitor_create", {"url": "u"}, in_sandbox=False, read_only=False)
    )
    assert verdict.needs_signoff and "0.81" in verdict.reason
    body = seen["body"]
    assert body["model"] == DECISIONS_MODEL and seen["auth"] == "Bearer sk-test"
    assert body["questions"][0]["type"] == "predicate"
    assert body["input"][0]["content"][1] == {
        "type": "input_json",
        "data": {
            "tool": "firecrawl_monitor_create",
            "arguments": {"url": "u"},
            "runs_in_disposable_sandbox": False,
            "server_marks_read_only": False,
        },
    }
    low, _ = _decisions_gate({"type": "predicate", "name": "needs_signoff", "probability": 0.1})
    assert not asyncio.run(low.judge("r", "firecrawl_scrape", {}, in_sandbox=False, read_only=False)).needs_signoff


def test_decisions_gate_fails_closed_on_a_refusal():
    gate, _ = _decisions_gate({"type": "refusal", "name": "needs_signoff"})
    assert asyncio.run(gate.judge("r", "bash", {"command": "ls"}, in_sandbox=True, read_only=False)).needs_signoff
