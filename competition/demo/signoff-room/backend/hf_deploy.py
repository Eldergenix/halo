"""Deploy the SignOff room's backend on Hugging Face: the model on an Inference Endpoint, the API on a CPU Space.

    python competition/demo/signoff-room/backend/hf_deploy.py endpoint --namespace <org>
    python competition/demo/signoff-room/backend/hf_deploy.py space --namespace <org> --endpoint-url <url> \
        --daily-gpu-minutes <n>

Runs where `hf auth login` has stored a token with write access to the namespace. `endpoint` serves the model on
Halo's vLLM image with the release's own chat template and the engine's muse_glimmer parsers, scaled to zero when
idle. `space` uploads this repository's committed halo/ and backend/ with space/Dockerfile and sets the Space's
ENDPOINT_URL and DAILY_GPU_MINUTES variables and HF_TOKEN secret (from SIGNOFF_ENDPOINT_TOKEN, a token that may call the endpoint).
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
MODEL_ID = "eldergenix/SignOff-Muse-Glimmer-30B"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
SPACE_README = """---
title: SignOff room API
emoji: 🖋️
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
The API behind the SignOff room demo. It runs no model itself; the model is on an Inference Endpoint.
"""


def deploy_endpoint(api: HfApi, args: argparse.Namespace) -> None:
    command = [
        "vllm", "serve", "/repository", "--served-model-name", MODEL_ID, "--port", "8000", "--dtype", "auto",
        "--max-model-len", "32768", "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
        "--reasoning-parser", "muse_glimmer", "--chat-template", "/repository/chat_template.jinja",
    ]  # fmt: skip
    settings = {
        "repository": MODEL_ID,
        "framework": "pytorch",
        "task": "text-generation",
        "accelerator": "gpu",
        "instance_size": args.instance_size,
        "instance_type": args.instance_type,
        "min_replica": 0,
        "max_replica": 1,
        "scale_to_zero_timeout": args.idle_minutes,
        "custom_image": {"url": VLLM_IMAGE, "port": 8000, "healthRoute": "/health"},
        "container_command": command,
    }
    try:
        endpoint = api.get_inference_endpoint(args.name, namespace=args.namespace)
        endpoint = endpoint.update(**settings)
    except HfHubHTTPError as exc:
        if exc.response is None or exc.response.status_code != 404:
            raise
        endpoint = api.create_inference_endpoint(
            args.name,
            namespace=args.namespace,
            region=args.region,
            type="authenticated",
            **settings,
        )
    print(f"{endpoint.name}: {endpoint.status}; first boot downloads ~60 GB of weights")  # noqa: T201 - CLI output
    endpoint.wait(timeout=args.wait_minutes * 60)
    print(f"ENDPOINT_URL={endpoint.url}")  # noqa: T201 - CLI output


def deploy_space(api: HfApi, args: argparse.Namespace) -> None:
    token = os.environ.get("SIGNOFF_ENDPOINT_TOKEN")
    if not token:
        raise SystemExit("set SIGNOFF_ENDPOINT_TOKEN to a token that may call the endpoint (read access suffices)")
    repo_id = f"{args.namespace}/{args.name}"
    with tempfile.TemporaryDirectory() as stage:
        archive = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "HEAD", "halo", "competition/demo/signoff-room/backend"],
            capture_output=True,
            check=True,
        )
        subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
        root = Path(stage)
        (root / "competition/demo/signoff-room/backend").rename(root / "backend")
        shutil.rmtree(root / "competition")
        (root / "Dockerfile").write_bytes((HERE / "space" / "Dockerfile").read_bytes())
        (root / "README.md").write_text(SPACE_README)
        api.create_repo(
            repo_id,
            repo_type="space",
            space_sdk="docker",
            space_hardware=args.hardware,
            private=args.private,
            exist_ok=True,
        )
        api.add_space_variable(repo_id, "ENDPOINT_URL", args.endpoint_url)
        api.add_space_variable(repo_id, "DAILY_GPU_MINUTES", str(args.daily_gpu_minutes))
        api.add_space_secret(repo_id, "HF_TOKEN", token)
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=stage, delete_patterns=["*"])
    host = repo_id.replace("/", "-").replace("_", "-").replace(".", "-").lower()
    print(f"VITE_SIGNOFF_API=https://{host}.hf.space")  # noqa: T201 - CLI output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="target", required=True)
    endpoint = sub.add_parser("endpoint")
    endpoint.add_argument("--namespace", required=True)
    endpoint.add_argument("--name", default="signoff-room")
    endpoint.add_argument("--region", default="us")
    # A dense 30B in bf16 is 60 GB, so one 80 GB A100 holds it with room for a 32k-token KV cache.
    endpoint.add_argument("--instance-type", default="nvidia-a100")
    endpoint.add_argument("--instance-size", default="x1")
    endpoint.add_argument("--idle-minutes", type=int, default=15)
    endpoint.add_argument("--wait-minutes", type=int, default=40)
    space = sub.add_parser("space")
    space.add_argument("--namespace", required=True)
    space.add_argument("--name", default="signoff-room-api")
    space.add_argument("--endpoint-url", required=True)
    space.add_argument("--private", action="store_true")
    # Docker Spaces on the free cpu-basic need HF PRO; cpu-upgrade is billed hourly instead.
    space.add_argument("--hardware", default="cpu-basic")
    space.add_argument("--daily-gpu-minutes", type=float, required=True)
    args = parser.parse_args()
    api = HfApi()
    (deploy_endpoint if args.target == "endpoint" else deploy_space)(api, args)


if __name__ == "__main__":
    main()
