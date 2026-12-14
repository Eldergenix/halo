"""The web API sends ``/agent`` input and its sign-offs to the harness, and everything else to the SignOff runner.

``agent`` imports Halo's SignOff environment, so a stand-in module takes its place here.
"""

import json
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _StubRunner:
    def __init__(self, stream_chat, model):
        pass

    async def start(self, session, text):
        yield {"type": "tool_result", "name": "signoff", "summary": f"signoff runner got {text}"}
        yield {"type": "done"}


class _StubSession:
    def __init__(self):
        self.id = "signoff-session"
        self.record = None

    @classmethod
    def draw(cls, rng):
        return cls()


sys.modules.setdefault("agent", types.SimpleNamespace(Session=_StubSession, SessionRunner=_StubRunner))

from test_harness import FakeHub, _call, build, scripted  # noqa: E402
from web import build_web  # noqa: E402


async def _never(payload):
    raise AssertionError("the SignOff model is not called in this test")
    yield


async def _awake():
    return None


def _events(response):
    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


def test_agent_input_and_its_sign_off_reach_the_harness_and_plain_input_does_not():
    chat, _ = scripted([{"tool_calls": [_call("firecrawl_monitor_create", {"url": "u"})]}, {"content": "watching"}])
    hub = FakeHub()
    harness = build(chat, hub=hub)
    web = build_web(_never, _awake, "m", 900, 3600, 240, build_harness=lambda tracked_chat: harness)
    with TestClient(web) as client:
        assert client.get("/health").json()["agent"] == {"tools": 3, "signoff_gate": "ask"}
        first = _events(client.post("/turn", json={"session_id": None, "input": "/agent watch u"}))
        session_id = first[0]["session_id"]
        assert any(e["type"] == "approval_request" for e in first) and not hub.calls
        second = _events(client.post("/turn", json={"session_id": session_id, "decision": "approve"}))
        assert hub.calls and any(e.get("text") == "watching" for e in second)
        plain = _events(client.post("/turn", json={"session_id": session_id, "input": "send 5 USDC"}))
        assert plain[1]["summary"] == "signoff runner got send 5 USDC"


def test_a_spent_gpu_budget_rests_signoff_turns_but_not_a_harness_on_its_own_model():
    chat, _ = scripted([{"content": "still here"}])
    harness = build(chat)
    web = build_web(_never, _awake, "m", 900, 0, 240, build_harness=lambda tracked_chat: harness)
    with TestClient(web) as client:
        assert client.post("/turn", json={"session_id": None, "input": "send 5 USDC"}).status_code == 503
        events = _events(client.post("/turn", json={"session_id": None, "input": "/agent hi"}))
        assert any(e.get("text") == "still here" for e in events)
