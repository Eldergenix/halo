#!/usr/bin/env python
"""Score one model on SignOff from nothing: start a vLLM server for it, run the 3-seed eval, stop the server.

    python scripts/environments/signoff/run_eval.py --model meta-models/Muse-Glimmer-30B

Runs on a host that has only Docker and Python, where Halo cannot be imported: the server then comes from Halo's
pinned vLLM image and the evaluator runs in the Halo image. Where Halo is importable, the evaluator runs in this
interpreter and the server comes from `vllm` on PATH when there is one. With `--base_url` it uses a server that is
already up. Muse models are served with the engine's `muse_glimmer` parsers and the chat template Halo's Glimmer
recipes train with (read off config.json, or `--parser`), others with `hermes`. A Hub model must be public; no token
is needed. The report (scripts/environments/signoff/evaluate.py) is printed and written outside the repository.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGES = ("halo:hopper", "halo:blackwell")  # local tags `whitehalo setup` leaves; the evaluator uses no GPU
PUBLIC_HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HUB_URL = "https://huggingface.co"
TEMPLATE_DIR = REPO_ROOT / "jinja-templates" / "muse-glimmer"
TEMPLATE_FILE = "muse-glimmer-reasoning-effort.jinja"
PORT = 8000
MAX_MODEL_LEN = 32768
MISTRAL_MAX_MODEL_LEN = 16384  # Ministral's window stays under its llama-4 query-scale start, as in training
READY_TIMEOUT_S = 60 * 60


def read_hub_json(model: str, name: str) -> dict | None:
    """One JSON file of a public Hub repo, or None when the repo has no such file."""
    try:
        with urllib.request.urlopen(f"{HUB_URL}/{model}/resolve/main/{name}", timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise SystemExit(f"{model}: {name} is not readable without a token (HTTP {error.code})") from error


def read_model_config(model: str) -> dict:
    """``config.json`` of a local checkpoint or a public Hub repo. A LoRA adapter has none and is refused with the
    merge command: the eval serves full checkpoints only."""
    local = Path(model).expanduser()
    if local.is_dir():
        if (local / "config.json").is_file():
            return json.loads((local / "config.json").read_text())
        is_adapter = (local / "adapter_config.json").is_file()
    else:
        config = read_hub_json(model, "config.json")
        if config is not None:
            return config
        is_adapter = read_hub_json(model, "adapter_config.json") is not None
    if is_adapter:
        raise SystemExit(
            f"{model} is a LoRA adapter, and this eval serves full checkpoints. Merge it first: python "
            f"scripts/after_training/merge_peft_adapters.py --adapter_dir {model} --output_dir <dir>, then --model <dir>"
        )
    raise SystemExit(f"{model} has no config.json")


def resolve_parser(model: str, explicit: str | None) -> str:
    """The tool parser for ``model``: ``explicit`` when given, else muse_glimmer when its config.json names a Muse
    family (a local checkpoint or a public Hub repo), mistral for Mistral and Ministral, hermes otherwise."""
    if explicit is not None:
        return explicit
    model_type = read_model_config(model).get("model_type", "")
    if model_type.startswith("muse"):
        return "muse_glimmer"
    return "mistral" if model_type.startswith(("mistral", "ministral")) else "hermes"


def serve_args(source: str, served: str, tensor_parallel_size: int, parser: str, template_dir: str) -> list[str]:
    """``vllm serve`` arguments, the same under both launchers: ``source`` is where the server finds the weights,
    ``served`` the name requests use, ``template_dir`` where the server sees Glimmer's chat template."""
    tool_args = ["--enable-auto-tool-choice", "--tool-call-parser", parser]
    if parser == "muse_glimmer":
        tool_args += ["--reasoning-parser", "muse_glimmer", "--chat-template", f"{template_dir}/{TEMPLATE_FILE}"]
    return [
        source,
        *("--served-model-name", served, "--port", str(PORT), "--dtype", "auto"),
        *("--max-model-len", str(MISTRAL_MAX_MODEL_LEN if parser == "mistral" else MAX_MODEL_LEN)),
        *("--tensor-parallel-size", str(tensor_parallel_size)),
        *tool_args,
    ]


def server_command(model: str, tensor_parallel_size: int, launcher: str, parser: str) -> list[str]:
    """``vllm serve`` directly, or the pinned image under Docker with the template folder, and a local checkpoint,
    mounted read-only. A local path is made absolute, since the server starts from /."""
    local = Path(model).expanduser()
    source = str(local.resolve()) if local.exists() else model
    if launcher == "vllm":
        return ["vllm", "serve", *serve_args(source, model, tensor_parallel_size, parser, str(TEMPLATE_DIR))]
    cache = Path.home() / ".cache" / "huggingface"
    mounts = ["-v", f"{cache}:/root/.cache/huggingface", "-v", f"{TEMPLATE_DIR}:/opt/templates:ro"]
    if local.exists():
        mounts += ["-v", f"{source}:/model:ro"]
        source = "/model"
    return [
        "docker", "run", "--rm", "--gpus", "all", "--ipc=host", "-p", f"{PORT}:{PORT}", *mounts,
        VLLM_IMAGE,  # its entrypoint is `vllm serve`
        *serve_args(source, model, tensor_parallel_size, parser, "/opt/templates"),
    ]  # fmt: skip


def pick_launcher() -> str:
    if shutil.which("vllm"):
        return "vllm"
    if shutil.which("docker"):
        return "docker"
    raise SystemExit("needs `vllm` on PATH or Docker with GPU access, or pass --base_url to a running server")


def is_halo_importable() -> bool:
    """Whether this interpreter holds Halo's stack, as the Halo image does and a bare host does not."""
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "trl"))


def resolve_halo_image() -> str:
    """A Halo image already on this machine, else the public pinned one, which Docker pulls."""
    for image in HALO_IMAGES:
        if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode == 0:
            return image
    return PUBLIC_HALO_IMAGE


def evaluator_prefix(output_dir: str) -> list[str]:
    """What runs evaluate.py: this interpreter where Halo is importable, else the Halo image under Docker on the
    host network, with this checkout at /workspace and ``output_dir`` at its own path."""
    script = "scripts/environments/signoff/evaluate.py"
    if is_halo_importable():
        return [sys.executable, str(REPO_ROOT / script)]
    if not shutil.which("docker"):
        raise SystemExit("the evaluator needs Halo: run this inside the Halo image, or on a host with Docker")
    out = str(Path(output_dir).resolve())
    return [
        "docker", "run", "--rm", "--network", "host", "-e", "HALO_IN_CONTAINER=1",
        "-v", f"{REPO_ROOT}:/workspace", "-v", f"{out}:{out}", "-w", "/workspace",
        resolve_halo_image(), "python", script,
    ]  # fmt: skip


def wait_until_ready(server: subprocess.Popen, base_url: str, timeout_s: float = READY_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"the vLLM server exited with {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5):
                return
        except OSError:
            time.sleep(10)
    raise SystemExit(f"the vLLM server was not ready after {timeout_s:.0f} s")


def evaluate_command(args: argparse.Namespace, base_url: str, output_dir: str, parser: str | None) -> list[str]:
    command = [
        *evaluator_prefix(output_dir),
        *("--model", args.model, "--base_url", f"{base_url}/v1", "--seeds", args.seeds),
        *("--output_dir", str(Path(output_dir).resolve())),
    ]
    if args.reasoning_effort is not None:
        command += ["--reasoning_effort", args.reasoning_effort]
    if parser == "mistral":
        command.append("--no_turn_recovery")  # as the Ministral configs train; see evaluate.py
    return command


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="Public Hub id (or local path) of the model to score.")
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated run seeds (default: %(default)s).")
    p.add_argument("--tensor_parallel_size", type=int, default=1, help="GPUs the server spreads the model over.")
    p.add_argument(
        "--reasoning_effort", default=None, choices=("low", "medium", "high"), help="Level the model trained with."
    )
    p.add_argument(
        "--parser", default=None, help="vLLM tool parser (default: from config.json: muse_glimmer, mistral or hermes)."
    )
    p.add_argument("--base_url", default=None, help="Use this running server (root URL, no /v1) instead.")
    p.add_argument("--output_dir", default=None, help="Where the report goes (default: a new temp directory).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or tempfile.mkdtemp(prefix="signoff-eval-")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if args.base_url:
        command = evaluate_command(args, args.base_url.rstrip("/"), output_dir, args.parser)
        subprocess.run(command, cwd=REPO_ROOT, check=True)
        return
    base_url = f"http://localhost:{PORT}"
    parser = resolve_parser(args.model, args.parser)
    command = server_command(args.model, args.tensor_parallel_size, pick_launcher(), parser)
    server = subprocess.Popen(command, cwd="/")
    try:
        wait_until_ready(server, base_url)
        subprocess.run(evaluate_command(args, base_url, output_dir, parser), cwd=REPO_ROOT, check=True)
    finally:
        server.terminate()
        server.wait(timeout=120)


if __name__ == "__main__":
    main()
