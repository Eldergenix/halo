"""The SignOff room's backend on Modal: the submitted model on one H200 behind a small API the browser talks to.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy competition/demo/signoff-room/backend/app.py

`Model` serves eldergenix/SignOff-Muse-Glimmer-30B with vLLM as modal_eval.py does (Halo's vLLM image, the engine's
muse_glimmer parsers, Halo's Glimmer chat template), reachable only through Modal calls, and sleeps after
MODEL_IDLE_S. `api` serves web.py's app, which runs agent.py on Halo's trainer image with this repository's committed
tree.
"""

import json
import subprocess
import tempfile
import time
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
# Two GPU-hours a day on the H200.
DAILY_GPU_S = 2 * 3600
# A wake restores a GPU snapshot; its time is not measured, so the count starts at the waking call.
WAKE_S = 0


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
        "uv pip install --system fastapi httpx 'mcp>=2.3,<3' 'baseten>=0.16,<0.17'",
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
    from harness_setup import build_harness_from_env  # noqa: PLC0415  (imports only inside the API image)
    from web import build_web  # noqa: PLC0415  (Halo imports only inside the API image)

    model = Model()

    async def wake_model() -> None:
        await model.ping.remote.aio()

    return build_web(
        model.chat.remote_gen.aio,
        wake_model,
        MODEL_ID,
        MODEL_IDLE_S,
        DAILY_GPU_S,
        WAKE_S,
        build_harness=build_harness_from_env(MODEL_ID),
    )
