"""SignOff decision tuning as one HF Jobs H200 job: rebuild the start checkpoint, train the adapter, merge, upload.

    python examples/sft/signoff/hf_decisions_job.py --bucket <namespace>/<bucket> --start_adapter /runs/<run>/checkpoint-<n>

Runs in Halo's hopper image with the committed tree at /workspace (examples/sft/signoff/launch_decisions_on_hf.sh
submits it). The input bucket is mounted read-only at /decisions and holds data/train.jsonl with data-receipt.json
from scripts/environments/signoff/decision_rows.py. Outputs go up through the hub client, never through a bucket
mount: a mount uploads in the background and drops files silently once the account's storage is full.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml
from safetensors import safe_open

logger = logging.getLogger(__name__)

CONFIG = Path("examples/sft/signoff/muse-glimmer-30b-signoff-decisions-lora.yaml")
WORKSPACE = Path("/workspace")
DATA = Path("/decisions/data")
SCRATCH = Path("/scratch/signoff-decisions")
HUB_CLIENT = "huggingface_hub==2.5.0"  # the image's client predates the bucket commands
PUBLISH_TIMEOUT_S = 5 * 60


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_weights(path: Path, names: set[str] | None = None) -> dict:
    """Digests of a merged checkpoint; raises unless its index, shard files and tensor names agree."""
    index = read_json(path / "model.safetensors.index.json")
    weights = index["weight_map"]
    if names is not None and set(weights) != names:
        raise ValueError("The merged checkpoint's tensor names differ from the start checkpoint's")
    shards = sorted(set(weights.values()))
    if not shards or {file.name for file in path.glob("*.safetensors")} != set(shards):
        raise ValueError("The weight index does not match the shard files")
    if not all(re.fullmatch(r"model-\d+-of-\d+\.safetensors", shard) for shard in shards):
        raise ValueError("Unexpected shard name")
    sizes, digests = {}, {}
    for shard in shards:
        with safe_open(path / shard, framework="pt", device="cpu") as tensors:
            if set(tensors.keys()) != {name for name, file in weights.items() if file == shard}:
                raise ValueError(f"Tensor index mismatch in {shard}")
        sizes[shard], digests[shard] = (path / shard).stat().st_size, file_sha256(path / shard)
    if sum(sizes.values()) < index["metadata"]["total_size"]:
        raise ValueError("Truncated checkpoint")
    return {
        "tensors": len(weights),
        "shard_bytes": sizes,
        "shard_sha256": digests,
        "sidecars_sha256": {
            name: file_sha256(path / name) if (path / name).exists() else None
            for name in ("config.json", "tokenizer.json", "chat_template.jinja")
        },
    }


def merge_adapter(adapter: Path, output: Path, env: dict) -> None:
    # The merge runs on CPU, clear of the trainer's GPU allocator.
    subprocess.run(
        ["halo", "run", "merge-peft-adapters", "--adapter_dir", str(adapter), "--output_dir", str(output)],
        check=True,
        cwd=WORKSPACE,
        env=dict(env, CUDA_VISIBLE_DEVICES=""),
    )


def install_hub_client(bucket: str) -> Path:
    """The `hf` binary of a hub client with bucket commands, in its own environment so the image's stack stays as
    built; raises unless it can read ``bucket``."""
    home = SCRATCH / "hub"
    subprocess.run(["uv", "venv", str(home)], check=True)
    subprocess.run(["uv", "pip", "install", "-p", str(home / "bin/python"), HUB_CLIENT], check=True)
    subprocess.run([str(home / "bin/hf"), "buckets", "info", bucket], check=True, stdout=subprocess.DEVNULL)
    return home / "bin/hf"


def list_bucket_sizes(bucket: str, prefix: str) -> dict[str, int]:
    request = urllib.request.Request(
        f"https://huggingface.co/api/buckets/{bucket}/tree/{prefix}?recursive=true",
        headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"]},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return {entry["path"]: entry.get("size") for entry in json.load(response)}


def publish(hf: Path, bucket: str, local: Path, prefix: str) -> int:
    """Uploads the folder ``local`` under ``prefix`` and returns its file count; raises unless the bucket lists
    every file at its size within PUBLISH_TIMEOUT_S."""
    subprocess.run([str(hf), "buckets", "sync", str(local), f"hf://buckets/{bucket}/{prefix}"], check=True)
    expected = {
        f"{prefix}/{file.relative_to(local)}": file.stat().st_size for file in local.rglob("*") if file.is_file()
    }
    deadline = time.monotonic() + PUBLISH_TIMEOUT_S
    while True:
        listed = list_bucket_sizes(bucket, prefix)
        missing = [path for path, size in expected.items() if listed.get(path) != size]
        if not missing:
            return len(expected)
        if time.monotonic() > deadline:
            raise TimeoutError(f"{len(missing)} files not in the bucket, first {missing[0]}")
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", required=True, help="<namespace>/<bucket> that receives out/<dataset sha16>/.")
    parser.add_argument(
        "--start_adapter", type=Path, required=True, help="Adapter directory of the env-GRPO checkpoint."
    )
    parser.add_argument("--start_adapter_sha256", help="Refuse a start adapter whose weights hash differs.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.time()
    data_receipt = read_json(DATA / "data-receipt.json")
    raw = (DATA / "train.jsonl").read_bytes()
    dataset_sha = hashlib.sha256(raw).hexdigest()
    if dataset_sha != data_receipt["sha256"]["train.jsonl"] or raw.count(b"\n") != data_receipt["rows"]:
        raise ValueError("train.jsonl differs from its data-receipt.json")
    prefix = f"out/{dataset_sha[:16]}"
    start_sha = file_sha256(args.start_adapter / "adapter_model.safetensors")
    if args.start_adapter_sha256 not in (None, start_sha):
        raise ValueError(f"The start adapter hashes to {start_sha}, not {args.start_adapter_sha256}")
    hf = install_hub_client(args.bucket)
    if f"{prefix}/receipt.json" in list_bucket_sizes(args.bucket, prefix):
        raise FileExistsError(f"{args.bucket}/{prefix} already holds a finished run")
    env = dict(os.environ, PYTHONPATH=str(WORKSPACE), TOKENIZERS_PARALLELISM="false")
    offline = dict(env, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")

    # The start checkpoint: the env-GRPO adapter merged into the base at the revision the adapter records.
    start_model = SCRATCH / "start" / "merged"
    shutil.copytree(args.start_adapter, SCRATCH / "start" / "adapter")
    merge_adapter(SCRATCH / "start" / "adapter", start_model, env)
    start_weights = verify_weights(start_model)
    logger.info("start checkpoint rebuilt at %.0fs", time.time() - start)

    dataset = SCRATCH / "train.jsonl"
    dataset.write_bytes(raw)
    recipe = yaml.safe_load((WORKSPACE / CONFIG).read_text())
    steps = math.ceil(data_receipt["rows"] / recipe["gradient_accumulation_steps"])
    recipe |= {
        "model_name_or_path": str(start_model),
        "dataset": [str(dataset)],
        "output_dir": str(SCRATCH / "checkpoints"),
        "save_steps": steps,
    }
    upload = SCRATCH / "upload"
    upload.mkdir()
    (upload / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    trained_from = time.time()
    subprocess.run(
        [sys.executable, "scripts/training/sft.py", str(upload / "recipe.yaml")],
        check=True,
        cwd=WORKSPACE,
        env=offline,
    )
    train_seconds = time.time() - trained_from
    adapter = SCRATCH / "checkpoints" / f"checkpoint-{steps}"
    state = read_json(adapter / "trainer_state.json")
    logged = [entry for entry in state["log_history"] if "loss" in entry]
    losses = [float(entry["loss"]) for entry in logged]
    if state["global_step"] != steps or len(losses) != steps or not all(map(math.isfinite, losses)):
        raise ValueError("Training stopped early or logged a non-finite loss")
    adapter_sha = file_sha256(adapter / "adapter_model.safetensors")
    shutil.copytree(adapter, upload / "adapter")
    logger.info("adapter %s trained at %.0fs", adapter_sha, time.time() - start)

    merged = SCRATCH / "merged"
    merge_adapter(adapter, merged, offline)
    proof = verify_weights(merged, names=set(read_json(start_model / "model.safetensors.index.json")["weight_map"]))
    if proof["sidecars_sha256"]["tokenizer.json"] != start_weights["sidecars_sha256"]["tokenizer.json"]:
        raise ValueError("The merged model lost the start checkpoint's tokenizer")
    if proof["shard_sha256"] == start_weights["shard_sha256"]:
        raise ValueError("The merged weights equal the start checkpoint")
    publish(hf, args.bucket, merged, f"{prefix}/merged")
    receipt = {
        "model": f"hf://buckets/{args.bucket}/{prefix}/merged",
        "adapter_sha256": adapter_sha,
        "start_adapter_sha256": start_sha,
        "start_weights": start_weights,
        "halo_commit": (WORKSPACE / ".halo-commit").read_text().strip(),
        "dataset_sha256": dataset_sha,
        "rows": data_receipt["rows"],
        "optimizer_steps": steps,
        "recipe_sha256": file_sha256(upload / "recipe.yaml"),
        "first_step_loss": losses[0],
        "last_step_loss": losses[-1],
        "mean_loss_first_10": sum(losses[:10]) / 10,
        "mean_loss_last_10": sum(losses[-10:]) / 10,
        "supervised_tokens_seen": logged[-1].get("num_unmasked_output_tokens_seen"),
        "input_tokens_seen": state.get("num_input_tokens_seen"),
        "merge": proof,
        "training_template_sha256": file_sha256(WORKSPACE / recipe["chat_template"]),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip(),
        "train_seconds": train_seconds,
        "seconds": time.time() - start,
        "job": os.environ.get("JOB_ID"),
    }
    # The receipt goes last: its presence in the bucket marks the run as finished.
    (upload / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    publish(hf, args.bucket, upload, prefix)
    logger.info(json.dumps({key: receipt[key] for key in ("model", "adapter_sha256", "optimizer_steps", "seconds")}))


if __name__ == "__main__":
    main()
