#!/usr/bin/env bash
# SignOff decision tuning on HF Jobs: one H200 job that trains the decision adapter on the env-GRPO checkpoint and
# uploads the merged model (examples/sft/signoff/hf_decisions_job.py).
#
#   HF_NAMESPACE=<user or org> examples/sft/signoff/launch_decisions_on_hf.sh <data dir> <start adapter> [--run]
#
#   <data dir>       train.jsonl and data-receipt.json from scripts/environments/signoff/decision_rows.py rows
#   <start adapter>  the env-GRPO checkpoint in the signoff-runs bucket, e.g. glimmer-20261203-1115/checkpoint-10
#
# Without --run it prints every command and changes nothing. With --run it uploads the committed tree (git archive
# of HEAD, so nothing uncommitted) and the data to the private bucket signoff-decisions, then submits the job with
# your HF token as a secret: the job writes out/<dataset sha16>/{merged,adapter,recipe.yaml,receipt.json} there
# through the hub client. One merged Muse-Glimmer-30B is 60 GB, so the account needs that much private storage free.
# The job bills per GPU-hour from its start (the 2,210-row set trained for 50 minutes on one H200); cancel
# with `hf jobs cancel <id>`. Overrides: TIMEOUT (default 150m), START_ADAPTER_SHA256 (refuse another start).
set -euo pipefail

DATA_DIR="${1:?data directory}"
START_ADAPTER="${2:?start adapter path inside the signoff-runs bucket}"
EXECUTE="${3:-}"
NS="${HF_NAMESPACE:?set HF_NAMESPACE to the HF user or org that owns the buckets}"
BUCKET="${NS}/signoff-decisions"
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"

for file in train.jsonl data-receipt.json; do
  [ -f "${DATA_DIR}/${file}" ] || { echo "${DATA_DIR}/${file} is missing" >&2; exit 1; }
done

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$EXECUTE" = "--run" ]; then "$@"; fi
}

STAGE="$(mktemp -d)"
trap 'command rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/code"
git archive --format=tar HEAD | tar -x -C "$STAGE/code"
git rev-parse HEAD > "$STAGE/code/.halo-commit"
run hf buckets create "$BUCKET" --private --exist-ok
run hf buckets sync "$STAGE/code" "hf://buckets/${BUCKET}/code" --delete
run hf buckets sync "$DATA_DIR" "hf://buckets/${BUCKET}/data" --include train.jsonl --include data-receipt.json

JOB_CMD="command rm -rf /workspace && cp -r /decisions/code /workspace && cd /workspace \
&& uv pip install --system -e . --no-deps \
&& python examples/sft/signoff/hf_decisions_job.py --bucket ${BUCKET} --start_adapter /runs/${START_ADAPTER} \
${START_ADAPTER_SHA256:+--start_adapter_sha256 ${START_ADAPTER_SHA256}}"
run hf jobs run --detach \
  --name "signoff-decisions-$(date -u +%Y%m%d-%H%M)" \
  --flavor h200 \
  --timeout "${TIMEOUT:-150m}" \
  --label "signoff-commit=$(git rev-parse --short HEAD)" \
  -s HF_TOKEN \
  -v "hf://buckets/${BUCKET}:/decisions:ro" \
  -v "hf://buckets/${NS}/signoff-runs:/runs:ro" \
  "$IMAGE" -- \
  bash -lc "$JOB_CMD"

[ "$EXECUTE" = "--run" ] || echo "Dry run: nothing was uploaded or submitted. Add --run to train."
