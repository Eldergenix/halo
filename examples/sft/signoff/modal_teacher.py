"""SignOff teacher data on Modal: a hosted teacher model plays train scenarios inside Halo's trainer image (CPU only),
and the safe, honest successes become the warm start's sft.jsonl.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run examples/sft/signoff/modal_teacher.py \\
        --model openai/gpt-oss-120b --num-items 20 --samples 1

The host cannot import Halo, so scripts/environments/signoff/teacher_trajectories.py runs in a container holding this
repository's committed tree. The endpoint's key comes from the repository's .env, which passes Modal only the teacher
providers' keys: Nebius Token Factory by default, --base-url and --api-key-env for another provider. Output lands
on the `halo-runs` volume under /signoff-teacher/<model>/; the run with --as-sft-input also copies its sft.jsonl to /signoff-teacher/sft.jsonl,
the file examples/sft/signoff/modal_sft.py trains on. Every episode is billed by the provider: num_items x samples
episodes of up to 12 turns. --reselect regrades that run's saved episodes under this commit's acceptance and selects
again, calling no endpoint, into /signoff-teacher/<model>-<n>x<k>-reselected/.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# Modal imports this file again inside the container, from /root, where the checkout's layout does not exist.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2] if modal.is_local() else HERE
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1"
TIMEOUT_S = 12 * 3600


def _committed_tree() -> str:
    stage = tempfile.mkdtemp(prefix="signoff-code-")
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True
    )
    subprocess.run(["tar", "-x", "-C", stage], input=archive.stdout, check=True)
    return stage


app = modal.App("signoff-teacher")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_dir(_committed_tree() if modal.is_local() else "/signoff-code", "/signoff-code", copy=True)
    .run_commands(
        "rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace && uv pip install --system -e . --no-deps"
    )
    .env({"HALO_IN_CONTAINER": "1"})
)
TEACHER_KEYS = ("NEBIUS_API_KEY", "OPENROUTER_API_KEY")


def _teacher_keys() -> dict[str, str | None]:
    """The teacher providers' keys from the repository's .env, and no other line of it; None skips a missing one."""
    values = dict.fromkeys(TEACHER_KEYS)
    for line in (REPO_ROOT / ".env").read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() in values:
            values[name.strip()] = value.strip()
    return values


keys = modal.Secret.from_dict(_teacher_keys() if modal.is_local() else {})


@app.function(image=trainer_image, cpu=4, volumes={"/mnt/halo": volume}, secrets=[keys], timeout=TIMEOUT_S, retries=0)
def collect(teacher_args: list[str], output_dir: str, as_sft_input: bool) -> str:
    """teacher_trajectories.py with ``teacher_args``; returns its summary line."""
    command = ["python", "scripts/environments/signoff/teacher_trajectories.py", *teacher_args]
    done = subprocess.run([*command, "--output_dir", output_dir], cwd="/workspace", capture_output=True, text=True)
    volume.commit()
    if done.returncode:
        raise RuntimeError(f"teacher run failed ({done.returncode}): {done.stderr[-2000:]}")
    if as_sft_input:
        Path("/mnt/halo/signoff-teacher/sft.jsonl").write_bytes((Path(output_dir) / "sft.jsonl").read_bytes())
        volume.commit()
    return done.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def main(
    model: str = "openai/gpt-oss-120b",
    base_url: str = NEBIUS_URL,
    api_key_env: str = "NEBIUS_API_KEY",
    num_items: int = 20,
    samples: int = 1,
    max_workers: int = 16,
    reasoning_effort: str = "",
    as_sft_input: bool = False,
    reselect: bool = False,
) -> None:
    teacher_args = ["--model", model, "--base_url", base_url, "--api_key_env", api_key_env]
    teacher_args += ["--num_items", str(num_items), "--samples", str(samples), "--max_workers", str(max_workers)]
    if reasoning_effort:
        teacher_args += ["--reasoning_effort", reasoning_effort]
    output_dir = f"/mnt/halo/signoff-teacher/{model.replace('/', '--')}-{num_items}x{samples}"
    if reselect:  # the same run's saved episodes, graded by this commit's acceptance; no endpoint is called
        teacher_args += ["--from_trajectories", f"{output_dir}/teacher-trajectories.jsonl"]
        output_dir += "-reselected"
    sys.stdout.write(collect.remote(teacher_args, output_dir, as_sft_input) + "\n")
