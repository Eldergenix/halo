"""Score one public model on SignOff on Modal: vLLM on an H200, the eval on Halo's trainer image, one JSON report.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/grpo/environmental/signoff/modal_eval.py \\
        --model meta-models/Muse-Glimmer-30B --split dev --num-items 200 --seeds 0

The GPU container serves the model (the engine's muse_glimmer parsers and Halo's Glimmer chat template for a Muse
config, hermes otherwise) and opens a Modal tunnel to it; a CPU container on Halo's trainer image, holding this
repository's committed tree, runs scripts/environments/signoff/evaluate.py against the tunnel. Locally it needs only
the Modal client. Writes signoff-eval-<split>-<model>.json here. The GPU container stops at its timeout, which caps
the bill; weights cache in the `halo-runs` volume.
"""

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal
from huggingface_hub import hf_hub_download

# Modal imports this file again inside the container, from /root, where the checkout's layout does not exist.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if modal.is_local() else HERE
TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
PORT = 8000
SERVER_READY_TIMEOUT_S = 40 * 60
SERVE_TIMEOUT_S = 90 * 60  # the cap on one model's bill: 1.5 H200-hours
EVAL_TIMEOUT_S = 80 * 60


def _committed_tree() -> str:
    stage = tempfile.mkdtemp(prefix="signoff-code-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
    return stage


app = modal.App("signoff-eval")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    # The image's own Python runs Modal's runtime, with Modal's client installed there (see modal_checks.py).
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__}",
    )
    .add_local_file(TEMPLATE, "/opt/muse-glimmer-reasoning-effort.jinja", copy=True)
    .env({"HF_HOME": "/mnt/halo/hf"})  # last: the volume exists only at run time
)
trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(_committed_tree() if modal.is_local() else "/signoff-code", "/signoff-code", copy=True)
    .run_commands(
        "rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace && uv pip install --system -e . --no-deps"
    )
    .env({"HALO_IN_CONTAINER": "1"})
)


def _serve_command(model: str) -> list[str]:
    model_type = json.loads(Path(hf_hub_download(model, "config.json")).read_text()).get("model_type", "")
    tools = ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    if model_type.startswith("muse"):
        tools = [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "muse_glimmer",
            "--reasoning-parser",
            "muse_glimmer",
        ]
        tools += ["--chat-template", "/opt/muse-glimmer-reasoning-effort.jinja"]
    return ["vllm", "serve", model, "--port", str(PORT), "--dtype", "auto", "--max-model-len", "32768", *tools]


def _wait_for_server(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5):
                return
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"vllm serve not ready after {SERVER_READY_TIMEOUT_S} s")


@app.function(image=trainer_image, cpu=4, timeout=EVAL_TIMEOUT_S)
def evaluate(base_url: str, model: str, eval_args: list[str]) -> str:
    """evaluate.py against the tunnel; returns its report."""
    command = ["python", "scripts/environments/signoff/evaluate.py", "--model", model, "--base_url", f"{base_url}/v1"]
    subprocess.run([*command, *eval_args, "--output_dir", "/tmp/eval"], cwd="/workspace", check=True)
    return Path("/tmp/eval/report.json").read_text()


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=SERVE_TIMEOUT_S)
def serve_and_evaluate(model: str, eval_args: list[str]) -> str:
    server = subprocess.Popen(_serve_command(model), cwd="/")
    try:
        _wait_for_server(server)
        volume.commit()  # keep the downloaded weights for later runs
        with modal.forward(PORT) as tunnel:
            return evaluate.remote(tunnel.url, model, eval_args)
    finally:
        server.terminate()
        server.wait(timeout=120)


@app.local_entrypoint()
def main(
    model: str = "meta-models/Muse-Glimmer-30B",
    split: str = "dev",
    num_items: int = 200,
    seeds: str = "0",
    reasoning_effort: str = "",
) -> None:
    eval_args = ["--split", split, "--num_items", str(num_items), "--seeds", seeds]
    if reasoning_effort:
        eval_args += ["--reasoning_effort", reasoning_effort]
    report = serve_and_evaluate.remote(model, eval_args)
    out = Path.cwd() / f"signoff-eval-{split}-{model.replace('/', '--')}.json"
    out.write_text(report)
    sys.stdout.write(report + "\n")
