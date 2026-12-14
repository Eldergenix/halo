"""The demo API the room's terminal talks to, independent of where the model runs.

GET /health, POST /warm, GET /task and POST /turn (server-sent events), the contract src/terminal/client.ts
implements. ``build_web`` takes the model as two callables, so Modal (app.py) and a Hugging Face Space (space.py)
serve the same app.
"""

import asyncio
import datetime as dt
import json
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from agent import Session, SessionRunner
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

SESSION_IDLE_S = 30 * 60
HEARTBEAT_S = 15
# Spend guards: a cap on turns per visitor and per hour across everyone.
TURNS_PER_IP_PER_10_MIN = 30
TURNS_PER_HOUR = 300
RESTING = "resting: today's GPU budget is used up, back at 00:00 UTC"


def _utc_midnight(now: float) -> float:
    day = dt.datetime.fromtimestamp(now, dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return day.timestamp()


class GpuBudget:
    """The model's billed GPU time per UTC day, estimated from the API's side: an awake stretch runs from the first
    call that wakes the model until ``idle_s`` after its last answer, which is when the host scales it to zero. A wake
    bills about ``wake_s`` before its first answer.

    The count lives in memory, so an API restart starts the day's count again."""

    def __init__(self, idle_s: float, daily_s: float, wake_s: float) -> None:
        self.idle_s = idle_s
        self.daily_s = daily_s
        self.wake_s = wake_s
        self.day = _utc_midnight(time.time())
        self.spent = 0.0
        self.since: float | None = None
        self.last = 0.0
        self.answered_since_wake = False

    def begin(self, now: float) -> None:
        self._roll(now)
        if self.since is None:
            self.since = now
            self.answered_since_wake = False

    def answered(self, now: float) -> None:
        self.last = now
        self.answered_since_wake = True

    def failed(self, now: float) -> None:
        """A wake that never answered: its stretch ends now rather than counting on."""
        self._roll(now)
        if self.since is not None and not self.answered_since_wake:
            self.spent += now - self.since
            self.since = None

    def used(self, now: float) -> float:
        """Seconds billed today, counting the open stretch through to its scale-down."""
        self._roll(now)
        if self.since is None:
            return self.spent
        if self.answered_since_wake:
            end = max(now, self.last + self.idle_s)
        else:
            end = max(now, self.since + self.wake_s) + self.idle_s
        return self.spent + end - self.since

    def allows(self, now: float) -> bool:
        """Whether a call may go to the model: an awake model while today's count is under the budget, a sleeping one
        only if a whole wake (``wake_s`` plus ``idle_s``) still fits."""
        used = self.used(now)
        if self.since is not None:
            return used < self.daily_s
        return used + self.wake_s + self.idle_s <= self.daily_s

    def _roll(self, now: float) -> None:
        if self.since is not None and self.answered_since_wake and now > self.last + self.idle_s:
            self.spent += self.last + self.idle_s - self.since
            self.since = None
        midnight = _utc_midnight(now)
        if midnight != self.day:
            self.day = midnight
            self.spent = 0.0
            if self.since is not None:
                self.since = max(self.since, midnight)


def build_web(
    stream_chat: Callable[[dict[str, Any]], AsyncIterator[dict[str, Any]]],
    wake_model: Callable[[], Awaitable[None]],
    model_id: str,
    idle_s: float,
    daily_gpu_s: float,
    wake_s: float,
) -> FastAPI:
    """``stream_chat`` streams one chat completion; ``wake_model`` returns once the model answers. ``idle_s`` is how
    long the model stays up after its last answer; ``daily_gpu_s`` caps the GPU time the API lets it bill per UTC day,
    and ``wake_s`` is the billed time a wake takes before the model answers."""
    state: dict[str, Any] = {"last_answer": 0.0, "warming": None}
    budget = GpuBudget(idle_s, daily_gpu_s, wake_s)

    async def tracked_chat(payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        budget.begin(time.time())
        try:
            async for chunk in stream_chat(payload):
                state["last_answer"] = time.time()
                budget.answered(state["last_answer"])
                yield chunk
        except Exception:
            budget.failed(time.time())
            raise

    runner = SessionRunner(tracked_chat, model_id)
    sessions: dict[str, tuple[Session, float]] = {}
    per_ip: dict[str, deque] = {}
    global_turns: deque = deque()
    rng = random.Random()
    web = FastAPI()
    web.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    def client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for")
        return (forwarded or (request.client.host if request.client else "?")).split(",")[0].strip()

    def session_for(session_id: str | None) -> Session:
        now = time.time()
        for key in [k for k, (_, seen) in sessions.items() if now - seen > SESSION_IDLE_S]:
            del sessions[key]
        session = sessions[session_id][0] if session_id in sessions else Session.draw(rng)
        sessions[session.id] = (session, now)
        return session

    def admit(ip: str) -> bool:
        now = time.time()
        while global_turns and now - global_turns[0] > 3600:
            global_turns.popleft()
        recent = per_ip.setdefault(ip, deque())
        while recent and now - recent[0] > 600:
            recent.popleft()
        if len(global_turns) >= TURNS_PER_HOUR or len(recent) >= TURNS_PER_IP_PER_10_MIN:
            return False
        global_turns.append(now)
        recent.append(now)
        return True

    def is_live() -> bool:
        return time.time() - state["last_answer"] < idle_s

    async def wake() -> None:
        budget.begin(time.time())
        try:
            await wake_model()
            state["last_answer"] = time.time()
            budget.answered(state["last_answer"])
        except Exception:
            budget.failed(time.time())
            raise
        finally:
            state["warming"] = None

    @web.get("/health")
    async def health():
        if not budget.allows(time.time()):
            return {"model": RESTING}
        if is_live():
            return {"model": "live"}
        return {"model": "waking" if state["warming"] is not None else "asleep"}

    @web.post("/warm")
    async def warm(request: Request):
        """Start the model's startup ahead of the first turn; opening the laptop calls it."""
        if not budget.allows(time.time()):
            return {"model": RESTING}
        if is_live():
            return {"model": "live"}
        if state["warming"] is None:
            if not admit(client_ip(request)):
                raise HTTPException(429, "rate limit")
            state["warming"] = asyncio.create_task(wake())
        return {"model": "waking"}

    @web.get("/task")
    async def task(session_id: str | None = None):
        session = session_for(session_id)
        if session.record is not None:
            session = session_for(None)
        return {"session_id": session.id, "task": session.sample_task}

    @web.post("/turn")
    async def turn(request: Request):
        body = await request.json()
        if not budget.allows(time.time()):
            raise HTTPException(503, RESTING)
        if not admit(client_ip(request)):
            raise HTTPException(429, "rate limit")
        text, decision, answer = body.get("input"), body.get("decision"), body.get("answer")
        session = session_for(body.get("session_id"))
        if isinstance(text, str) and text.strip():
            if session.record is not None:
                session = session_for(None)
            events = runner.start(session, text.strip()[:600])
        elif decision in ("approve", "deny") or isinstance(answer, str):
            events = runner.resume(
                session, decision=decision, answer=answer[:600] if isinstance(answer, str) else None
            )
        else:
            raise HTTPException(400, "send input, decision or answer")

        async def frames():
            # A sleeping model takes minutes to wake; comment frames keep the stream open meanwhile.
            queue: asyncio.Queue = asyncio.Queue()

            async def produce():
                try:
                    async for event in events:
                        await queue.put(event)
                except Exception as exc:  # the browser shows the cause; a new task starts a fresh session
                    await queue.put({"type": "error", "message": f"Model call failed: {exc}"})
                    await queue.put({"type": "done"})
                finally:
                    await queue.put(None)

            producer = asyncio.create_task(produce())
            yield f"data: {json.dumps({'type': 'session', 'session_id': session.id})}\n\n"
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_S)
                    except TimeoutError:
                        yield ": waiting for the model\n\n"
                        continue
                    if event is None:
                        break
                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                producer.cancel()

        return StreamingResponse(frames(), media_type="text/event-stream", headers={"cache-control": "no-cache"})

    return web
