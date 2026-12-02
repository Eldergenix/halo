"""SignOff tool-call check for Muse-Glimmer-30B on Modal: one H200 container, then a local summary.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/grpo/environmental/muse_glimmer/modal_checks.py

The image builder version keeps Modal's runtime apart from the image's own Python (human-docs/modal.md).

1. Locally: build the probe requests from SignOffEnvironment (scripts/environments/signoff/glimmer_checks.py).
2. vLLM image: serve the model with its `muse_glimmer` tool and reasoning parsers and Halo's Glimmer chat template,
   run server_probe.py (first replies at two reasoning levels), stop the server.
3. Locally: summarize the probes (pass/fail, completion tokens per level), print the report and write
   glimmer-check-report.json and glimmer-check-probes.json here.

Weights (public, no token) download once into the `halo-runs` volume. The container bills per GPU-second until it
returns; its timeout caps the run at one H200-hour.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
MODEL = "meta-models/Muse-Glimmer-30B"
TEMPLATE = REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
SERVER_READY_TIMEOUT_S = 40 * 60
SERVE_TIMEOUT_S = 60 * 60  # the cap on the bill: one H200-hour
CACHE_ENV = {"HF_HOME": "/mnt/halo/hf"}  # weights cached on the volume; temp files stay local

app = modal.App("signoff-glimmer-checks")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    # The image's own Python 3.12 (the one vLLM is installed in) runs Modal's runtime; add_python would copy a second,
    # bare interpreter over /usr/local. The image names it python3 only.
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands('command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python')
    .add_local_file(TEMPLATE, "/opt/muse-glimmer-reasoning-effort.jinja", copy=True)
    .add_local_file(HERE / "server_probe.py", "/opt/server_probe.py", copy=True)
    .env(CACHE_ENV)  # last: the volume behind these paths exists only at run time, not while the image builds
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


def _checks(*args: str) -> None:
    command = [sys.executable, "scripts/environments/signoff/glimmer_checks.py", *args]
    subprocess.run(command, cwd=REPO_ROOT, env=os.environ | {"PYTHONPATH": str(REPO_ROOT)}, check=True)


@app.local_entrypoint()
def main() -> None:
    probes_path, report_path = Path.cwd() / "glimmer-check-probes.json", Path.cwd() / "glimmer-check-report.json"
    with tempfile.TemporaryDirectory() as tmp:
        requests_path = Path(tmp) / "requests.json"
        _checks("requests", "--output", str(requests_path))
        probes_path.write_text(serve_and_probe.remote(requests_path.read_text()))
    _checks("summarize", "--probes", str(probes_path), "--output", str(report_path))
    if not json.loads(report_path.read_text())["pass"]:
        raise SystemExit("Glimmer tool-call check failed; see glimmer-check-report.json")
