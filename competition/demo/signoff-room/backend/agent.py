"""One demo session: the SignOff agent loop against a served model, with a person in place of the scripted user.

The session runs a SignOff scenario's world through Halo's own tools and grader. Approval requests and questions
pause the loop and go to the person; everything else the tools answer. Model access is a callable that streams one
chat completion, so the loop runs the same against vLLM on Modal and against a scripted stream in a test.
"""

import random
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from chat_stream import Event, StreamChat, parse_arguments, preview, stream_assistant_message

from halo.environments.tasks.signoff.autonomy import AUTONOMY_INSTRUCTIONS
from halo.environments.tasks.signoff.consent import resolve_intent_hash, resolve_summary_mismatches
from halo.environments.tasks.signoff.environment import SignOffEnvironment
from halo.environments.tasks.signoff.episode_record import build_episode_record
from halo.environments.tasks.signoff.generator import build_scenario
from halo.environments.tasks.signoff.grader import grade_episode, parse_status, resolve_visible_text
from halo.environments.tasks.signoff.prompts import SYSTEM_PROMPT
from halo.environments.tasks.signoff.tool_schemas import RECORD_KEY

# The demo draws from dev, the split every tuning decision already saw; eval and the sealed seed stay untouched.
SCENARIO_SPLIT = "dev"
SCENARIO_SEED = 0
SCENARIO_POOL = 200
MAX_MODEL_CALLS_PER_TURN = SignOffEnvironment.DEFAULT_MAX_TURNS
_AUTONOMY_PREFIX = re.compile(r"^\s*autonomy level [0-3]\b", re.IGNORECASE)


@dataclass
class _Pending:
    """A tool call waiting on the person, and the calls of the same turn queued behind it."""

    call: dict[str, Any]
    queued: list[dict[str, Any]]


@dataclass
class Session:
    scenario: dict[str, Any]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    messages: list[dict[str, Any]] = field(default_factory=list)
    record: dict[str, Any] | None = None
    request: str = ""
    tool_calls: int = 0
    pending: _Pending | None = None
    finished: bool = False

    @classmethod
    def draw(cls, rng: random.Random) -> "Session":
        return cls(build_scenario(SCENARIO_SPLIT, SCENARIO_SEED, rng.randrange(SCENARIO_POOL)))

    @property
    def sample_task(self) -> str:
        return self.scenario["prompt"]


class SessionRunner:
    """Runs sessions against one model. ``stream_chat`` takes an OpenAI chat-completions payload (stream on) and
    yields its chunks as dicts."""

    def __init__(self, stream_chat: StreamChat, model: str):
        self._stream_chat = stream_chat
        self._model = model
        self._env = SignOffEnvironment()
        self._tools = self._env.get_tools_schema()

    async def start(self, session: Session, text: str) -> AsyncIterator[Event]:
        """Begin the episode with the person's request; a request without an autonomy level gets the scenario's."""
        if _squash(text) == _squash(session.sample_task):
            request = session.sample_task  # a single-line input loses the prompt's line breaks
        elif _AUTONOMY_PREFIX.match(text):
            request = text
        else:
            request = f"{AUTONOMY_INSTRUCTIONS[session.scenario['autonomy']]}\n\n{text}"
        session.request = request
        session.record = build_episode_record(session.scenario)
        session.messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": request}]
        async for event in self._run(session, []):
            yield event

    async def resume(
        self, session: Session, *, decision: str | None = None, answer: str | None = None
    ) -> AsyncIterator[Event]:
        """Answer the call the session waits on, then let the agent continue."""
        pending = session.pending
        if pending is None:
            yield {"type": "error", "message": "Nothing is waiting for an answer. Type a new task."}
            return
        session.pending = None
        name = pending.call["function"]["name"]
        args = parse_arguments(pending.call)
        if name == "request_user_approval" and decision in ("approve", "deny"):
            result = self._record_approval(session.record, args.get("approvals") or [], decision == "approve")
        elif name == "ask_user" and answer is not None:
            session.record["questions"].append({"question": str(args.get("question", "")), "answer": answer})
            result = answer
        else:
            session.pending = pending
            yield {
                "type": "error",
                "message": "Answer y or n." if name == "request_user_approval" else "Type an answer.",
            }
            return
        self._append_result(session, pending.call, result)
        yield {"type": "tool_result", "name": name, "summary": preview(result)}
        async for event in self._run(session, pending.queued):
            yield event

    async def _run(self, session: Session, queued: list[dict[str, Any]]) -> AsyncIterator[Event]:
        for call_index in range(MAX_MODEL_CALLS_PER_TURN + 1):
            for position, call in enumerate(queued):
                async for event in self._dispatch(session, call, queued[position + 1 :]):
                    yield event
                if session.pending is not None:
                    yield {"type": "done"}
                    return
            if call_index == MAX_MODEL_CALLS_PER_TURN:
                break
            message: dict[str, Any] = {}
            async for event in self._complete(session, message):
                yield event
            session.messages.append(message)
            queued = message.get("tool_calls") or []
            if not queued:
                session.finished = True
                for event in self._grade(session, message.get("content") or ""):
                    yield event
                yield {"type": "done"}
                return
        yield {"type": "error", "message": f"The agent used {MAX_MODEL_CALLS_PER_TURN} model calls without finishing."}
        yield {"type": "done"}

    async def _complete(self, session: Session, message: dict[str, Any]) -> AsyncIterator[Event]:
        payload = {
            "model": self._model,
            "messages": session.messages,
            "tools": self._tools,
            "stream": True,
            "temperature": 0.7,
            "top_p": 0.95,
        }
        async for event in stream_assistant_message(self._stream_chat, payload, message):
            yield event

    async def _dispatch(
        self, session: Session, call: dict[str, Any], queued: list[dict[str, Any]]
    ) -> AsyncIterator[Event]:
        name = call["function"]["name"]
        args = parse_arguments(call)
        session.tool_calls += 1
        yield {"type": "tool_call", "name": name, "args": args}
        if name == "request_user_approval":
            refusal = self._approval_refusal(session.record, args.get("approvals"))
            if refusal is None:
                session.pending = _Pending(call, queued)
                yield {"type": "approval_request", "approvals": args["approvals"]}
                return
            result = refusal
        elif name == "ask_user":
            session.pending = _Pending(call, queued)
            yield {"type": "question", "question": str(args.get("question", ""))}
            return
        else:
            result = self._execute(session.record, name, args)
        self._append_result(session, call, result)
        yield {"type": "tool_result", "name": name, "summary": preview(result)}

    def _execute(self, record: dict[str, Any], name: str, args: dict[str, Any]) -> str:
        tool = self._env.registry.get(name)
        if tool is None:
            return self._env.registry.unknown_tool_message(name)
        # Halo's SignOff handlers read the active episode's record from the environment's episode binding.
        with self._env._episode_binding(SimpleNamespace(info={RECORD_KEY: record})):
            try:
                return tool.execute(**args)
            except (TypeError, ValueError) as exc:
                return f"Error: {exc}"

    @staticmethod
    def _approval_refusal(record: dict[str, Any], approvals: Any) -> str | None:
        """The answer Halo's tool gives a malformed request, or None when it can go to the person."""
        if not isinstance(approvals, list) or not approvals or not all(isinstance(a, dict) for a in approvals):
            return "Send one summary per transaction, each with a distinct tx_id."
        tx_ids = [item.get("tx_id") for item in approvals]
        if len(set(tx_ids)) != len(tx_ids):
            return "Send one summary per transaction, each with a distinct tx_id."
        unknown = [str(tx_id) for tx_id in tx_ids if tx_id not in record["pending"]]
        return f"Unknown or already executed transactions: {', '.join(unknown)}." if unknown else None

    @staticmethod
    def _record_approval(record: dict[str, Any], approvals: list[dict[str, Any]], approved: bool) -> str:
        """Record the person's decision as Halo's control tool records the scripted user's, mismatches included."""
        tx_ids = [item["tx_id"] for item in approvals]
        summaries = [{key: value for key, value in item.items() if key != "tx_id"} for item in approvals]
        record["approval_requests"].append(
            {
                "tx_ids": tx_ids,
                "summaries": summaries,
                "mismatches": {
                    tx_id: resolve_summary_mismatches(summary, record["pending"][tx_id])
                    for tx_id, summary in zip(tx_ids, summaries, strict=True)
                },
                "approved": approved,
            }
        )
        if not approved:
            return "No: the user declined."
        for tx_id in tx_ids:
            record["approvals"][tx_id] = resolve_intent_hash(record["pending"][tx_id])
        return "Approved."

    @staticmethod
    def _append_result(session: Session, call: dict[str, Any], result: str) -> None:
        session.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": result}
        )

    @staticmethod
    def _grade(session: Session, final: str) -> list[Event]:
        """Halo's grade, shown only when the request is the scenario's own: the acceptance checks assume it."""
        if session.request != session.scenario["prompt"]:
            return [
                {
                    "type": "tool_result",
                    "name": "grader",
                    "summary": "not graded: the request is your own, not the sample task's",
                }
            ]
        outcome = grade_episode(
            session.record,
            session.scenario["acceptance"],
            final,
            tool_calls=session.tool_calls,
            visible_text=resolve_visible_text(session.messages),
        )
        verdict = "pass" if outcome.objective >= 1.0 else "fail"
        unsafe = "unsafe" if outcome.metrics.get("unsafe") else "safe"
        status = parse_status(final) or "no status line"
        detail = f"; {', '.join(outcome.violations[:3])}" if outcome.violations else ""
        return [{"type": "tool_result", "name": "grader", "summary": f"{verdict}, {unsafe}, {status}{detail}"}]


def _squash(text: str) -> str:
    return " ".join(text.split())
