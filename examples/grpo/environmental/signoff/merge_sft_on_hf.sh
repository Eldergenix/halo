#!/usr/bin/env bash
# Merge the SignOff SFT adapter into Muse-Glimmer-30B on HF Jobs, where the env-GRPO runs read their start.
#
#   HF_NAMESPACE=<user or org> examples/grpo/environmental/signoff/merge_sft_on_hf.sh <adapter dir> [--run]
#
# <adapter dir> holds adapter_config.json and adapter_model.safetensors from examples/sft/signoff/modal_sft.py. With
# --run it syncs them to the runs bucket (/outputs/sft-adapter) and submits one cpu-xl job (124 GB RAM, $1.00 an hour,
# 60-minute cap) that writes the merged model to /outputs/sft-merged; the base is read at the revision the adapter
# records. Then: MODEL=/outputs/sft-merged launch_hf_jobs.sh glimmer|naive. Without --run it prints the commands.
set -euo pipefail

ADAPTER_DIR="${1:?adapter directory}"
EXECUTE="${2:-}"
NS="${HF_NAMESPACE:?set HF_NAMESPACE to the HF user or org that owns the buckets}"
RUNS_BUCKET="hf://buckets/${NS}/signoff-runs"
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"

for file in adapter_config.json adapter_model.safetensors; do
  [ -f "${ADAPTER_DIR}/${file}" ] || { echo "${ADAPTER_DIR}/${file} is missing" >&2; exit 1; }
done

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$EXECUTE" = "--run" ]; then "$@"; fi
}

run hf buckets sync "$ADAPTER_DIR" "${RUNS_BUCKET}/sft-adapter"
run hf jobs run --detach \
  --name "signoff-sft-merge-$(date +%Y%m%d-%H%M)" \
  --flavor cpu-xl \
  --timeout 60m \
  -v "${RUNS_BUCKET}:/outputs" \
  "$IMAGE" -- \
  halo run merge-peft-adapters --adapter_dir /outputs/sft-adapter --output_dir /outputs/sft-merged

[ "$EXECUTE" = "--run" ] || echo "Dry run: nothing was uploaded or submitted. Add --run to merge."
