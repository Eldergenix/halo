"""The SignOff room's backend on Modal: the submitted model on one H200 behind a small API the browser talks to.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy competition/demo/signoff-room/backend/app.py

`Model` serves eldergenix/SignOff-Muse-Glimmer-30B with vLLM as modal_eval.py does (Halo's vLLM image, the engine's
muse_glimmer parsers, Halo's Glimmer chat template), reachable only through Modal calls, and sleeps after
MODEL_IDLE_S. `api` is the public ASGI app: GET /health, POST /warm, GET /task, POST /turn (server-sent events), the contract in
src/terminal/client.ts. It runs agent.py on Halo's trainer image with this repository's committed tree.
"""

import asyncio
import json
import random
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if modal.is_local() else Path("/workspace")
TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
MODEL_ID = "eldergenix/SignOff-Muse-Glimmer-30B"
PORT = 8000
MODEL_IDLE_S = 10 * 60
MODEL_STARTUP_S = 30 * 60
SESSION_IDLE_S = 30 * 60
HEARTBEAT_S = 15
# Spend guards: one GPU at most, and a cap on turns per visitor and per hour across everyone.
TURNS_PER_IP_PER_10_MIN = 30
TURNS_PER_HOUR = 300
ALLOWED_ORIGINS = ["*"]


def _committed_tree() -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    stage = tempfile.mkdtemp(prefix="signoff-demo-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit], cwd=REPO_ROOT, check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
    return stage


app = modal.App("signoff-room")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__} httpx",
    )
    .add_local_file(TEMPLATE, "/opt/muse-glimmer-reasoning-effort.jinja", copy=True)
    # Weights and vLLM's compile cache live on the volume, so a wake skips the download and the recompile.
    # VLLM_SERVER_DEV_MODE serves /sleep and /wake_up, which the memory snapshot needs.
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_CACHE_ROOT": "/mnt/halo/vllm-cache", "VLLM_SERVER_DEV_MODE": "1"})
)
api_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(_committed_tree() if modal.is_local() else "/signoff-code", "/signoff-code", copy=True)
    .run_commands(
        "rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace && uv pip install --system -e . --no-deps",
        "uv pip install --system fastapi httpx",
    )
    .env({"HALO_IN_CONTAINER": "1", "PYTHONPATH": "/workspace/competition/demo/signoff-room/backend"})
)


@app.cls(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    scaledown_window=MODEL_IDLE_S,
    max_containers=1,
    timeout=MODEL_STARTUP_S,
    retries=0,
    # A wake restores the loaded, slept server from a CPU + GPU memory snapshot instead of booting vLLM again.
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=16)
class Model:
    @modal.enter(snap=True)
    def load(self) -> None:
        """Before the snapshot: start vLLM, run one tool-calling turn through it, then put it to sleep."""
        command = [
            "vllm", "serve", MODEL_ID, "--port", str(PORT), "--dtype", "auto", "--max-model-len", "32768",
            "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
            "--reasoning-parser", "muse_glimmer", "--chat-template", "/opt/muse-glimmer-reasoning-effort.jinja",
            "--enable-sleep-mode",
        ]  # fmt: skip
        self.server = subprocess.Popen(command)
        deadline = time.monotonic() + MODEL_STARTUP_S
        while not self._is_healthy():
            if self.server.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {self.server.returncode} before it was ready")
            if time.monotonic() > deadline:
                raise TimeoutError(f"vllm serve not ready after {MODEL_STARTUP_S} s")
            time.sleep(5)
        warmup = {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Check my balances."}],
            "tools": [{"type": "function", "function": {"name": "get_balances", "description": "Wallet balances",
                                                         "parameters": {"type": "object", "properties": {}}}}],
            "max_tokens": 64,
        }  # fmt: skip
        self._post("/v1/chat/completions", warmup)
        self._post("/sleep?level=1")

    @modal.enter(snap=False)
    def wake(self) -> None:
        import httpx  # noqa: PLC0415  (installed in the vLLM image only)

        self._post("/wake_up")
        self.client = httpx.AsyncClient(base_url=f"http://localhost:{PORT}", timeout=None)

    @staticmethod
    def _is_healthy() -> bool:
        import httpx  # noqa: PLC0415

        try:
            return httpx.get(f"http://localhost:{PORT}/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    @staticmethod
    def _post(path: str, payload: dict | None = None) -> None:
        import httpx  # noqa: PLC0415

        httpx.post(f"http://localhost:{PORT}{path}", json=payload, timeout=300).raise_for_status()

    @modal.method()
    def ping(self) -> bool:
        """Returns once the server is up: a call wakes a sleeping container and waits through its startup."""
        return True

    @modal.method()
    async def chat(self, payload: dict):
        """Stream one chat completion from the local server, one decoded chunk per yield."""
        async with self.client.stream("POST", "/v1/chat/completions", json=payload | {"model": MODEL_ID}) as res:
            if res.status_code != 200:
                body = (await res.aread()).decode(errors="replace")[:500]
                raise RuntimeError(f"vLLM answered HTTP {res.status_code}: {body}")
            async for line in res.aiter_lines():
                if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                    yield json.loads(line[5:])

    @modal.exit()
    def stop(self) -> None:
        self.server.terminate()


@app.function(image=api_image, cpu=2, memory=4096, scaledown_window=SESSION_IDLE_S, max_containers=1, timeout=900)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def api():
    from agent import Session, SessionRunner  # noqa: PLC0415  (Halo imports only inside the API image)
    from fastapi import FastAPI, HTTPException, Request  # noqa: PLC0415
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
    from fastapi.responses import StreamingResponse  # noqa: PLC0415

    model = Model()
    state = {"last_answer": 0.0, "warming": None}

    async def stream_chat(payload: dict):
        async for chunk in model.chat.remote_gen.aio(payload):
            state["last_answer"] = time.time()
            yield chunk

    runner = SessionRunner(stream_chat, MODEL_ID)
    sessions: dict[str, tuple[Session, float]] = {}
    per_ip: dict[str, deque] = {}
    global_turns: deque = deque()
    rng = random.Random()
    web = FastAPI()
    web.add_middleware(
        CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"]
    )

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
        return time.time() - state["last_answer"] < MODEL_IDLE_S

    async def wake() -> None:
        try:
            await model.ping.remote.aio()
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
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
        if is_live():
            return {"model": "live"}
        if state["warming"] is None:
            if not admit(ip.strip()):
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
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
        if not admit(ip.strip()):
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
