"""Score one public model on SignOff on Modal: vLLM on an H200, the eval on Halo's trainer image, one JSON report.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/grpo/environmental/signoff/modal_eval.py \\
        --model meta-models/Muse-Glimmer-30B --split dev --num-items 200 --seeds 0

A checkpoint on the `halo-runs` volume is scored by its path: --model /mnt/halo/checkpoints/sft-signoff-glimmer-merged.

The GPU container serves the model (the engine's muse_glimmer parsers and Halo's Glimmer chat template for a Muse
config, mistral for Ministral, hermes otherwise, or --parser) and opens a Modal tunnel to it; a CPU container on Halo's trainer image, holding this
repository's committed tree, runs scripts/environments/signoff/evaluate.py against the tunnel. Locally it needs only
the Modal client. Writes signoff-eval-<split>-<model>.json here; the data, trajectories and report stay on the
`halo-runs` volume under /signoff-eval/<split>-<model>-<commit>/<time and settings>/, where the weights cache too.
"""

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import modal

# Modal imports this file again inside the container, from /root, where the checkout's layout does not exist.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if modal.is_local() else HERE
TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
PORT = 8000
# Startup plus the eval fits inside the GPU function's limit. That limit bounds one attempt; retries=0 stops retries on
# errors, though Modal may still restart a crashed container, and startup and storage bill separately.
SERVER_READY_TIMEOUT_S = 30 * 60
EVAL_TIMEOUT_S = 60 * 60
SERVE_TIMEOUT_S = 100 * 60


def _head_commit() -> str:
    """The one commit a run ships and is filed under, resolved once."""
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return done.stdout.strip()


COMMIT = _head_commit() if modal.is_local() else ""


def _committed_tree() -> str:
    stage = tempfile.mkdtemp(prefix="signoff-code-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", COMMIT], cwd=REPO_ROOT, check=True, capture_output=True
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


def resolve_parser(model_type: str) -> str:
    """The vLLM tool parser for a config's model_type: Muse's own, Mistral's for Ministral and Mistral, else hermes."""
    if model_type.startswith("muse"):
        return "muse_glimmer"
    if model_type.startswith(("mistral", "ministral")):
        return "mistral"
    return "hermes"


def _serve_command(model: str, parser: str) -> list[str]:
    """Runs in the GPU container, where huggingface_hub comes with vLLM; the host needs only Modal."""
    if not parser:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415  (container-only dependency)

        # a checkpoint on the volume (the merged SFT model, say) carries its own config; a Hub id is fetched
        local = Path(model) / "config.json"
        config = local if local.is_file() else Path(hf_hub_download(model, "config.json"))
        parser = resolve_parser(json.loads(config.read_text()).get("model_type", ""))
    window = (
        "16384" if parser == "mistral" else "32768"
    )  # Ministral's window stays under its llama-4 query-scale start
    tools = ["--enable-auto-tool-choice", "--tool-call-parser", parser]
    if parser == "muse_glimmer":
        tools += ["--reasoning-parser", "muse_glimmer", "--chat-template", "/opt/muse-glimmer-reasoning-effort.jinja"]
    return ["vllm", "serve", model, "--port", str(PORT), "--dtype", "auto", "--max-model-len", window, *tools]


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


@app.function(image=trainer_image, cpu=4, volumes={"/mnt/halo": volume}, timeout=EVAL_TIMEOUT_S, retries=0)
def evaluate(base_url: str, model: str, eval_args: list[str], output_dir: str) -> str:
    """evaluate.py against the tunnel, its data, trajectories and report kept on the volume; returns the report."""
    command = ["python", "scripts/environments/signoff/evaluate.py", "--model", model, "--base_url", f"{base_url}/v1"]
    try:
        subprocess.run([*command, *eval_args, "--output_dir", output_dir], cwd="/workspace", check=True)
    finally:
        volume.commit()
    return (Path(output_dir) / "report.json").read_text()


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=SERVE_TIMEOUT_S, retries=0)
def serve_and_evaluate(model: str, parser: str, eval_args: list[str], output_dir: str) -> str:
    server = subprocess.Popen(_serve_command(model, parser), cwd="/")
    try:
        _wait_for_server(server)
        volume.commit()  # keep the downloaded weights for later runs
        with modal.forward(PORT) as tunnel:
            return evaluate.remote(tunnel.url, model, eval_args, output_dir)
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
    parser: str = "",
) -> None:
    eval_args = ["--split", split, "--num_items", str(num_items), "--seeds", seeds]
    if reasoning_effort:
        eval_args += ["--reasoning_effort", reasoning_effort]
    if parser == "mistral" or (not parser and "istral" in model.lower()):
        eval_args.append("--no_turn_recovery")  # as the Ministral configs train; see evaluate.py
    # One directory per invocation, named by its settings, so a rerun never overwrites an earlier run's evidence.
    settings = f"n{num_items}-s{seeds.replace(',', '_')}-{reasoning_effort or 'default'}"
    run = f"{time.strftime('%Y%m%d-%H%M%S')}-{settings}-{uuid.uuid4().hex[:8]}"
    output_dir = f"/mnt/halo/signoff-eval/{split}-{model.replace('/', '--')}-{COMMIT[:12]}/{run}"
    sys.stdout.write(
        f"commit {COMMIT}; trajectories and report go to halo-runs:{output_dir.removeprefix('/mnt/halo')}\n"
    )
    report = serve_and_evaluate.remote(model, parser, eval_args, output_dir)
    out = Path.cwd() / f"signoff-eval-{split}-{model.replace('/', '--')}.json"
    out.write_text(report)
    sys.stdout.write(report + "\n")
