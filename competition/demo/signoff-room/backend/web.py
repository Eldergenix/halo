"""The demo API the room's terminal talks to, independent of where the model runs.

GET /health, POST /warm, GET /task and POST /turn (server-sent events), the contract src/terminal/client.ts
implements. ``build_web`` takes the model as two callables, so Modal (app.py) and a Hugging Face Space (space.py)
serve the same app.
"""

import asyncio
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


def build_web(
    stream_chat: Callable[[dict[str, Any]], AsyncIterator[dict[str, Any]]],
    wake_model: Callable[[], Awaitable[None]],
    model_id: str,
    idle_s: float,
) -> FastAPI:
    """``stream_chat`` streams one chat completion; ``wake_model`` returns once the model answers. ``idle_s`` is how
    long the model stays up after its last answer."""
    state: dict[str, Any] = {"last_answer": 0.0, "warming": None}

    async def tracked_chat(payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        async for chunk in stream_chat(payload):
            state["last_answer"] = time.time()
            yield chunk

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
        try:
            await wake_model()
            state["last_answer"] = time.time()
        finally:
            state["warming"] = None

    @web.get("/health")
    async def health():
        if is_live():
            return {"model": "live"}
        return {"model": "waking" if state["warming"] is not None else "asleep"}

    @web.post("/warm")
    async def warm(request: Request):
        """Start the model's startup ahead of the first turn; opening the laptop calls it."""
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
