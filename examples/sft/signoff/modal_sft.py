"""SignOff warm start on one Modal H200: LoRA SFT of Muse-Glimmer-30B on the teacher data, then a merged checkpoint.

    modal volume put halo-runs <teacher output dir>/sft.jsonl /signoff-teacher/sft.jsonl
    modal run examples/sft/signoff/modal_sft.py

The image is Halo's Hopper release with the committed tree of this repository (git archive of HEAD, so nothing
uncommitted) in place of its /workspace checkout, which lacks SignOff. Checkpoints and the merged model land on the
`halo-runs` volume under /checkpoints. Follows human-docs/modal.md. Runs bill per GPU-second until the function returns.

The merged model serves the Modal evals (G3). The env-GRPO run on HF Jobs starts from the adapter instead, a few hundred
MB to move: fetch it and merge it there (examples/grpo/environmental/signoff/merge_sft_on_hf.sh).

    modal volume get halo-runs /checkpoints/sft-signoff-glimmer-lora/adapter_config.json <dir>/
    modal volume get halo-runs /checkpoints/sft-signoff-glimmer-lora/adapter_model.safetensors <dir>/
"""

import subprocess
import tempfile
from pathlib import Path

import modal

# Modal imports this file again inside the container, from /root, where neither the checkout nor git exists.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
CONFIG = "examples/sft/signoff/muse-glimmer-30b-signoff-sft-lora.yaml"
OUTPUT = "/mnt/halo/checkpoints/sft-signoff-glimmer-lora"
MERGED = "/mnt/halo/checkpoints/sft-signoff-glimmer-merged"


def _committed_tree() -> str:
    """HEAD of this repository, unpacked into a temporary directory."""
    stage = tempfile.mkdtemp(prefix="signoff-code-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
    return stage


app = modal.App("signoff-sft-glimmer")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(_committed_tree() if modal.is_local() else "/signoff-code", "/signoff-code", copy=True)
    .run_commands(
        "rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace && uv pip install --system -e . --no-deps"
    )
    # After the build step: the volume behind HF_HOME exists only at run time.
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=6 * 3600,
    retries=0,
)
def train() -> int:
    for subdir in ("hf/datasets", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    steps = [
        ["halo", "launch", "sft", CONFIG, "--", f"--output_dir={OUTPUT}"],
        ["halo", "run", "merge-peft-adapters", "--adapter_dir", OUTPUT, "--output_dir", MERGED],
    ]
    for step in steps:
        code = subprocess.run(step, cwd="/workspace").returncode
        volume.commit()
        if code:
            return code
    return 0


@app.local_entrypoint()
def main() -> None:
    code = train.remote()
    if code:
        raise SystemExit(code)
