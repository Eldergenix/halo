"""Day 2 Muse-Glimmer-30B checks on Modal: two H200 containers, one after the other.

    modal run examples/grpo/environmental/muse_glimmer/modal_checks.py

1. Locally: build the probe requests from SignOffEnvironment (scripts/environments/signoff/glimmer_checks.py).
2. vLLM image: serve the model with the Muse tool parser plugin, run server_probe.py (parsing at two reasoning
   strengths, and the server's log-probs of its sampled tokens), stop the server.
3. Hopper image with this repository's committed tree: re-score those tokens in transformers, through the full
   forward and Halo's chunked head path, and count the LoRA targets. Prints the report and writes
   glimmer-check-report.json here.

Weights (public, no token) download once into the `halo-runs` volume. Both containers bill per GPU-second until they
return; their timeouts cap the run near 1.5 H200-hours.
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
SERVER_READY_TIMEOUT_S = 40 * 60
# Caps that bound the bill: about 1.5 H200-hours if both containers run to their limit.
SERVE_TIMEOUT_S = 60 * 60
SCORE_TIMEOUT_S = 30 * 60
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
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .add_local_file(HERE / "muse_tool_parser.py", "/opt/muse_tool_parser.py", copy=True)
    .add_local_file(HERE / "server_probe.py", "/opt/server_probe.py", copy=True)
    .env(CACHE_ENV)  # last: the volume behind these paths exists only at run time, not while the image builds
)
trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(_committed_tree(), "/signoff-code", copy=True)
    .run_commands(
        "rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace && uv pip install --system -e . --no-deps"
    )
    .env(CACHE_ENV | {"HALO_IN_CONTAINER": "1"})  # after the build step, whose temp files can't go to the volume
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
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/muse_tool_parser.py",
        "--tool-call-parser", "muse_glimmer",
    ]  # fmt: skip
    server = subprocess.Popen(command, cwd="/")
    try:
        _wait_for_server(server)
        volume.commit()  # keep the downloaded weights for the trainer container
        probe = ["python", "/opt/server_probe.py", "--model", MODEL, "--requests", "/tmp/requests.json"]
        subprocess.run([*probe, "--output", "/tmp/probes.json"], check=True)
        return Path("/tmp/probes.json").read_text()
    finally:
        server.terminate()
        server.wait(timeout=120)


@app.function(image=trainer_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=SCORE_TIMEOUT_S)
def score(probes_json: str) -> str:
    Path("/tmp/probes.json").write_text(probes_json)
    checks = ["python", "scripts/environments/signoff/glimmer_checks.py", "trainer", "--probes", "/tmp/probes.json"]
    subprocess.run([*checks, "--output", "/tmp/report.json"], cwd="/workspace", check=True)
    return Path("/tmp/report.json").read_text()


@app.local_entrypoint()
def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        requests_path = Path(tmp) / "requests.json"
        build = [
            sys.executable,
            "scripts/environments/signoff/glimmer_checks.py",
            "requests",
            "--output",
            str(requests_path),
        ]
        subprocess.run(build, cwd=REPO_ROOT, env=os.environ | {"PYTHONPATH": str(REPO_ROOT)}, check=True)
        probes = serve_and_probe.remote(requests_path.read_text())
    report = score.remote(probes)
    (Path.cwd() / "glimmer-check-report.json").write_text(report)
    if not json.loads(report)["pass"]:
        raise SystemExit("Glimmer checks failed; see glimmer-check-report.json")
