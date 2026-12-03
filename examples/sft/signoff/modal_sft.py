"""SignOff warm start on one Modal H200: LoRA SFT of Muse-Glimmer-30B on the teacher data, then a merged checkpoint.

    modal volume put halo-runs <teacher output dir>/sft.jsonl /signoff-teacher/sft.jsonl
    modal run examples/sft/signoff/modal_sft.py                # train on one H200, then merge on CPU
    modal run examples/sft/signoff/modal_sft.py --merge-only   # merge an adapter already trained
    modal run examples/sft/signoff/modal_sft.py --mixed       # use the prepared 56-step direct-answer mix

The image is Halo's Hopper release with the committed tree of this repository (git archive of HEAD, so nothing
uncommitted) in place of its /workspace checkout, which lacks SignOff. Checkpoints and the merged model land on the
`halo-runs` volume under /checkpoints. Follows human-docs/modal.md. Runs bill per GPU-second until the function returns.

The merged model serves the Modal evals (G3). The env-GRPO run on HF Jobs starts from the adapter instead, a few hundred
MB to move: fetch it and merge it there (examples/grpo/environmental/signoff/merge_sft_on_hf.sh).

    modal volume get halo-runs /checkpoints/sft-signoff-glimmer-lora/checkpoint-<last>/adapter_config.json <dir>/
    modal volume get halo-runs /checkpoints/sft-signoff-glimmer-lora/checkpoint-<last>/adapter_model.safetensors <dir>/
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# Modal imports this file again inside the container, from /root, where neither the checkout nor git exists.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
CONFIG = "examples/sft/signoff/muse-glimmer-30b-signoff-sft-lora.yaml"
OUTPUT = "/mnt/halo/checkpoints/sft-signoff-glimmer-lora"
MERGED = "/mnt/halo/checkpoints/sft-signoff-glimmer-merged"
MIXED_CONFIG = "/mnt/halo/signoff-teacher-mixed/recipe.yaml"
MIXED_OUTPUT = "/mnt/halo/checkpoints/sft-signoff-glimmer-mixed-lora"
MIXED_MERGED = "/mnt/halo/checkpoints/sft-signoff-glimmer-mixed-merged"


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
def train(mixed: bool = False) -> int:
    for subdir in ("hf/datasets", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    config, output = (MIXED_CONFIG, MIXED_OUTPUT) if mixed else (CONFIG, OUTPUT)
    if mixed and (Path(output) / "checkpoint-56" / "adapter_model.safetensors").is_file():
        raise FileExistsError("The 56-step mixed adapter already exists. Use --mixed --merge-only to merge it.")
    code = subprocess.run(
        ["halo", "launch", "sft", config, "--", f"--output_dir={output}"], cwd="/workspace"
    ).returncode
    volume.commit()
    return code


def latest_adapter(output: Path) -> Path:
    """Where the trained adapter is: the output directory itself, else its newest checkpoint holding one (the trainer
    leaves the final adapter in checkpoint-<last step> when the last step is a save step)."""
    if (output / "adapter_config.json").is_file():
        return output
    saved = [d for d in output.glob("checkpoint-*") if (d / "adapter_config.json").is_file()]
    if not saved:
        raise FileNotFoundError(f"no adapter under {output}")
    return max(saved, key=lambda d: int(d.name.removeprefix("checkpoint-")))


# CPU with the memory a 30B bf16 merge needs: the base loads whole, the adapter folds in, the result is written out.
@app.function(image=image, cpu=8, memory=196_608, volumes={"/mnt/halo": volume}, timeout=2 * 3600, retries=0)
def merge(mixed: bool = False) -> str:
    adapter = Path(MIXED_OUTPUT) / "checkpoint-56" if mixed else latest_adapter(Path(OUTPUT))
    merged = MIXED_MERGED if mixed else MERGED
    command = ["halo", "run", "merge-peft-adapters", "--adapter_dir", str(adapter), "--output_dir", merged]
    subprocess.run(command, cwd="/workspace", check=True)
    volume.commit()
    return str(adapter)


@app.local_entrypoint()
def main(merge_only: bool = False, mixed: bool = False) -> None:
    if not merge_only and (code := train.remote(mixed)):
        raise SystemExit(code)
    sys.stdout.write(f"merged {merge.remote(mixed)} into {MIXED_MERGED if mixed else MERGED}\n")
