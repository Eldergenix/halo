"""SignOff tool-call check for Muse-Glimmer-30B on Modal: one H200 container, with CPU steps on Halo's image.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/grpo/environmental/muse_glimmer/modal_checks.py

The image builder version keeps Modal's runtime apart from the image's own Python (human-docs/modal.md). Locally it
needs only the Modal client: every step that imports Halo runs in a container on Halo's trainer image with this
repository's committed tree (git archive of HEAD).

1. CPU, trainer image: build the probe requests from SignOffEnvironment (scripts/environments/signoff/glimmer_checks.py).
2. H200, vLLM image: serve the model with its `muse_glimmer` tool and reasoning parsers and Halo's Glimmer chat template,
   run server_probe.py (first replies at two reasoning levels), stop the server.
3. CPU, trainer image: summarize the probes (pass/fail, completion tokens per level). Writes glimmer-check-report.json
   and glimmer-check-probes.json here.

Weights (public, no token) download once into the `halo-runs` volume. The GPU container bills per GPU-second until it
returns; its timeout caps the run at one H200-hour.
"""

import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

# Modal imports this file again inside the container, from /root, where the checkout's layout does not exist.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3] if modal.is_local() else HERE
MODEL = "meta-models/Muse-Glimmer-30B"
TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
SERVER_READY_TIMEOUT_S = 40 * 60
SERVE_TIMEOUT_S = 60 * 60  # the cap on the bill: one H200-hour
CACHE_ENV = {"HF_HOME": "/mnt/halo/hf"}  # weights cached on the volume; temp files stay local


def _committed_tree() -> str:
    stage = tempfile.mkdtemp(prefix="signoff-code-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
    return stage


app = modal.App("signoff-glimmer-checks")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    # The image's own Python 3.12 (the one vLLM is installed in) runs Modal's runtime, with Modal's client installed
    # there at the local version: add_python would copy a second, bare interpreter over /usr/local, and the image's
    # PYTHONPATH (Halo's vLLM patches) keeps Modal's mounted dependencies out of reach. It names Python python3 only.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir --break-system-packages modal=={modal.__version__}",
    )
    .add_local_file(TEMPLATE, "/opt/muse-glimmer-reasoning-effort.jinja", copy=True)
    .add_local_file(HERE / "server_probe.py", "/opt/server_probe.py", copy=True)
    .env(CACHE_ENV)  # last: the volume behind these paths exists only at run time, not while the image builds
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


def _wait_for_server(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5):
                return
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"vllm serve not ready after {SERVER_READY_TIMEOUT_S} s")


@app.function(image=trainer_image, cpu=2, timeout=15 * 60)
def run_checks(command: str, payload: str = "") -> str:
    """``glimmer_checks.py <command>`` on Halo's image: ``requests`` returns them, ``summarize`` scores ``payload``."""
    Path("/tmp/in.json").write_text(payload)
    args = ["--probes", "/tmp/in.json"] if command == "summarize" else []
    script = ["python", "scripts/environments/signoff/glimmer_checks.py", command, *args, "--output", "/tmp/out.json"]
    subprocess.run(script, cwd="/workspace", check=True)
    return Path("/tmp/out.json").read_text()


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=SERVE_TIMEOUT_S)
def serve_and_probe(requests_json: str) -> str:
    Path("/tmp/requests.json").write_text(requests_json)
    command = [
        "vllm", "serve", MODEL, "--port", "8000", "--dtype", "auto", "--max-model-len", "32768",
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
        "--chat-template", "/opt/muse-glimmer-reasoning-effort.jinja",
    ]  # fmt: skip
    server = subprocess.Popen(command, cwd="/")
    try:
        _wait_for_server(server)
        volume.commit()  # keep the downloaded weights for later runs
        probe = ["python", "/opt/server_probe.py", "--model", MODEL, "--requests", "/tmp/requests.json"]
        subprocess.run([*probe, "--output", "/tmp/probes.json"], check=True)
        return Path("/tmp/probes.json").read_text()
    finally:
        server.terminate()
        server.wait(timeout=120)


@app.local_entrypoint()
def main() -> None:
    probes = serve_and_probe.remote(run_checks.remote("requests"))
    (Path.cwd() / "glimmer-check-probes.json").write_text(probes)
    report = run_checks.remote("summarize", probes)
    (Path.cwd() / "glimmer-check-report.json").write_text(report)
    if not json.loads(report)["pass"]:
        raise SystemExit("Glimmer tool-call check failed; see glimmer-check-report.json")
