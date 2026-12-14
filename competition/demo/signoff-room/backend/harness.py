"""A Freehand-style agent harness for the room's terminal: a shell, the model's own memory, and a meter.

After Freehand (Zeng et al., arXiv 2612.02442): the prompt only describes the loop, the model acts through one
``bash`` tool in a sandbox, it can rewrite its own history in ``transcript.json``, and every tool result ends with a
one-line meter. Two additions keep a public demo safe: the configured MCP servers' tools (Firecrawl's web tools) sit
beside ``bash``, and a sign-off gate pauses any call it judges consequential until the person approves it.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from chat_stream import Event, StreamChat, parse_arguments, preview, stream_assistant_message
from mcp_servers import McpHub
from sandboxes import Sandbox
from signoff_gate import SignoffGate

TRANSCRIPT = "transcript.json"
BASH_TIMEOUT_S = 60
MAX_BASH_TIMEOUT_S = 300
_EDITABLE_ROLES = {"user", "assistant", "tool"}
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a command in a persistent bash working directory inside your sandbox.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "number", "description": f"Seconds before the command is stopped (default "
                              f"{BASH_TIMEOUT_S}, at most {MAX_BASH_TIMEOUT_S})."},
            },
            "required": ["command"],
        },
    },
}  # fmt: skip


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def build_prompt(workdir: str, mcp_tool_count: int) -> str:
    """The descriptive system prompt: how the loop works and what the model can see, and no rules for the task."""
    web = (
        f" You also have {mcp_tool_count} web tools from Firecrawl (search, scrape, crawl, map, interact and more); "
        "they run outside the sandbox."
        if mcp_tool_count
        else ""
    )
    return (
        "You work in a loop. Each turn you may call tools; their results come back to you, and the loop continues "
        "until you reply without a tool call, which ends your turn and shows your reply to the person.\n\n"
        f"You have a `bash` tool that runs commands in a disposable Linux sandbox, working directory {workdir}. "
        "You choose each command's timeout and may write scripts or install what you need there." + web + "\n\n"
        f"Your conversation history, without this message, is the file {workdir}/{TRANSCRIPT}, a JSON list of chat "
        "messages. It is written before each of your turns, and if you change it with bash, your edited version "
        "becomes your history from the next turn on. You may prune, condense or reorganize it as you see fit.\n\n"
        "Every tool result ends with a meter line: turn, context size, tokens used so far, cost where known, and "
        "elapsed time. Some calls that act outside the sandbox pause until the person signs them off; a declined "
        "call comes back saying so.\n\n"
        "Nothing else is decided for you. How you approach the task and how you use your context are yours to manage."
    )


@dataclass
class Meter:
    """Running totals for one session; prices are dollars per million tokens, and 0 hides the cost."""

    input_price: float = 0.0
    output_price: float = 0.0
    started: float = field(default_factory=time.monotonic)
    turn: int = 0
    context: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def record(self, usage: dict[str, Any], estimated_context: int) -> None:
        self.turn += 1
        prompt = int(usage.get("prompt_tokens") or 0)
        self.context = prompt or estimated_context
        self.prompt_tokens += prompt
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost(self) -> float:
        return (self.prompt_tokens * self.input_price + self.completion_tokens * self.output_price) / 1e6

    def status_line(self) -> str:
        cost = f" · ${self.cost:.4f}" if self.input_price or self.output_price else ""
        return (
            f"[meter] turn {self.turn} · context {self.context / 1000:.1f}k tok · total "
            f"{self.total_tokens / 1000:.1f}k tok ({self.cached_tokens / 1000:.1f}k cached){cost} · "
            f"{time.monotonic() - self.started:.0f} s"
        )


@dataclass
class HarnessLimits:
    """Caps a public demo needs: model calls per person turn, tokens and dollars per session, and model dollars and
    new sessions (each one a sandbox) per UTC day across everyone. The day's counts live in memory."""

    turns_per_input: int = 24
    session_tokens: int = 400_000
    session_cost: float = 0.50
    daily_cost: float = 5.0
    daily_sessions: int = 100


@dataclass
class _Pending:
    call: dict[str, Any]
    queued: list[dict[str, Any]]


@dataclass
class HarnessSession:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    sandbox: Sandbox | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    meter: Meter = field(default_factory=Meter)
    request: str = ""
    pending: _Pending | None = None
    written: str | None = None
    turn_start: int = 0


class Harness:
    """Runs harness sessions against one model. ``stream_chat`` takes an OpenAI chat-completions payload (stream on)
    and yields its chunks; ``open_sandbox`` makes a session's sandbox on its first command."""

    def __init__(
        self,
        stream_chat: StreamChat,
        model: str,
        hub: McpHub,
        gate: SignoffGate,
        open_sandbox: Callable[[], Awaitable[Sandbox]],
        limits: HarnessLimits,
        prices: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.stream_chat = stream_chat
        self._model = model
        self._hub = hub
        self._gate = gate
        self._open_sandbox = open_sandbox
        self._limits = limits
        self._prices = prices
        self.tools: list[dict[str, Any]] = []
        self._day = _utc_day()
        self._spent_today = 0.0
        self._sessions_today = 0

    @property
    def gate_name(self) -> str:
        return self._gate.name

    async def open(self) -> None:
        """Connect the MCP servers and list their tools beside ``bash``."""
        await self._hub.open()
        self.tools = [BASH_TOOL, *self._hub.tools]

    async def shutdown(self) -> None:
        await self._hub.close()

    def new_session(self) -> HarnessSession:
        return HarnessSession(meter=Meter(*self._prices))

    async def send(self, session: HarnessSession, text: str) -> AsyncIterator[Event]:
        """Add the person's message and run the loop until the model replies without a tool call or a call waits."""
        if session.pending is not None:
            yield {"type": "error", "message": "A call is waiting for your sign-off. Answer y or n."}
            yield {"type": "done"}
            return
        if session.sandbox is None:
            self._roll_day()
            if self._sessions_today >= self._limits.daily_sessions:
                yield {"type": "error", "message": "The agent has started all of today's sessions. Back at 00:00 UTC."}
                yield {"type": "done"}
                return
            self._sessions_today += 1
            session.sandbox = await self._open_sandbox()
            session.messages = [
                {"role": "system", "content": build_prompt(session.sandbox.workdir, len(self._hub.tools))}
            ]
        session.request = text
        session.messages.append({"role": "user", "content": text})
        async for event in self._loop(session, []):
            yield event

    async def resume(self, session: HarnessSession, decision: str) -> AsyncIterator[Event]:
        """Run or decline the call waiting on the person, then let the model continue."""
        pending = session.pending
        if pending is None or decision not in ("approve", "deny"):
            yield {"type": "error", "message": "Nothing is waiting for a sign-off."}
            yield {"type": "done"}
            return
        session.pending = None
        name = pending.call["function"]["name"]
        if decision == "approve":
            result = await self._execute(session, name, parse_arguments(pending.call))
        else:
            result = "The person declined this call; it did not run. Do not repeat it unless the person asks."
        self._append_result(session, pending.call, result)
        yield {"type": "tool_result", "name": name, "summary": preview(result)}
        async for event in self._loop(session, pending.queued):
            yield event

    async def close(self, session: HarnessSession) -> None:
        if session.sandbox is not None:
            await session.sandbox.close()

    async def _loop(self, session: HarnessSession, queued: list[dict[str, Any]]) -> AsyncIterator[Event]:
        for _ in range(self._limits.turns_per_input + 1):
            for position, call in enumerate(queued):
                async for event in self._dispatch(session, call, queued[position + 1 :]):
                    yield event
                if session.pending is not None:
                    yield {"type": "done"}
                    return
            if queued and session.written is not None:
                await self._adopt_transcript_edit(session)
            queued = []
            refusal = self._over_budget(session)
            if refusal:
                yield {"type": "error", "message": refusal}
                yield {"type": "done"}
                return
            await self._write_transcript(session)
            message: dict[str, Any] = {}
            usage: dict[str, Any] = {}
            payload = {
                "model": self._model,
                "messages": session.messages,
                "tools": self.tools,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            async for event in stream_assistant_message(self.stream_chat, payload, message, usage):
                yield event
            cost_before = session.meter.cost
            session.meter.record(usage, len(json.dumps(session.messages)) // 4)
            self._roll_day()
            self._spent_today += session.meter.cost - cost_before
            message.pop("reasoning_content", None)  # providers reject it on the way back in
            session.turn_start = len(session.messages)
            session.messages.append(message)
            queued = message.get("tool_calls") or []
            if not queued:
                yield {"type": "tool_result", "name": "meter", "summary": session.meter.status_line()}
                yield {"type": "done"}
                return
        yield {"type": "error", "message": f"Stopped after {self._limits.turns_per_input} model calls in one turn."}
        yield {"type": "done"}

    def _over_budget(self, session: HarnessSession) -> str | None:
        meter = session.meter
        if meter.total_tokens >= self._limits.session_tokens:
            return f"This session used its {self._limits.session_tokens:,} tokens. Start a new one with /agent new."
        if meter.cost >= self._limits.session_cost:
            return f"This session used its ${self._limits.session_cost:.2f} budget. Start a new one with /agent new."
        self._roll_day()
        if self._spent_today >= self._limits.daily_cost:
            return "The agent has used today's model budget. Back at 00:00 UTC."
        return None

    def _roll_day(self) -> None:
        day = _utc_day()
        if day != self._day:
            self._day, self._spent_today, self._sessions_today = day, 0.0, 0

    async def _dispatch(
        self, session: HarnessSession, call: dict[str, Any], queued: list[dict[str, Any]]
    ) -> AsyncIterator[Event]:
        name = call["function"]["name"]
        args = parse_arguments(call)
        yield {"type": "tool_call", "name": name, "args": args}
        if name != "bash" and self._hub.server_of(name) is None:
            result = f"Error: there is no tool named {name!r}."
        else:
            verdict = await self._gate.judge(
                session.request, name, args, in_sandbox=name == "bash", read_only=self._hub.is_read_only(name)
            )
            if verdict.needs_signoff:
                session.pending = _Pending(call, queued)
                details = f"{preview(json.dumps(args))}  [{verdict.reason}]"
                yield {
                    "type": "approval_request",
                    "approvals": [{"tx_id": call["id"], "action": name, "details": details}],
                }
                return
            result = await self._execute(session, name, args)
        self._append_result(session, call, result)
        yield {"type": "tool_result", "name": name, "summary": preview(result)}

    async def _execute(self, session: HarnessSession, name: str, args: dict[str, Any]) -> str:
        if name == "bash":
            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                return "Error: bash needs a command."
            timeout = min(float(args.get("timeout_s") or BASH_TIMEOUT_S), MAX_BASH_TIMEOUT_S)
            return (await session.sandbox.run(command, timeout)).format_for_model()
        return await self._hub.call(name, args)

    @staticmethod
    def _append_result(session: HarnessSession, call: dict[str, Any], result: str) -> None:
        content = f"{result}\n{session.meter.status_line()}"
        session.messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})

    async def _write_transcript(self, session: HarnessSession) -> None:
        session.written = json.dumps(session.messages[1:], indent=1, ensure_ascii=False)
        await session.sandbox.write(f"{session.sandbox.workdir}/{TRANSCRIPT}", session.written)

    async def _adopt_transcript_edit(self, session: HarnessSession) -> None:
        """If the model rewrote the transcript during this turn's calls, its version replaces the history it saw;
        the turn's own assistant message and results, which the file never held, stay after it."""
        tail = session.messages[session.turn_start :]
        try:
            text = await session.sandbox.read(f"{session.sandbox.workdir}/{TRANSCRIPT}")
            if text == session.written:
                return
            edited = validate_transcript(json.loads(text))
        except (OSError, ValueError, TypeError) as exc:
            tail[-1]["content"] += f"\n[harness] {TRANSCRIPT} edit not applied: {exc}"
            return
        session.messages = [session.messages[0], *edited, *tail]


def validate_transcript(messages: Any) -> list[dict[str, Any]]:
    """Raise ``ValueError`` unless ``messages`` is a list of user/assistant/tool chat messages whose every tool result
    answers a tool call made earlier in the list."""
    if not isinstance(messages, list):
        raise ValueError("the transcript must be a JSON list of messages")
    calls: set[str] = set()
    answered: set[str] = set()
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in _EDITABLE_ROLES:
            raise ValueError(f"message {index} needs a role of user, assistant or tool")
        for call in message.get("tool_calls") or []:
            calls.add(call.get("id"))
        if message["role"] == "tool" and message.get("tool_call_id") not in calls:
            raise ValueError(f"message {index} answers a tool call the transcript does not hold")
        if message["role"] == "tool":
            answered.add(message["tool_call_id"])
    if calls - answered:
        raise ValueError("every tool call in the transcript needs its result")
    return messages
