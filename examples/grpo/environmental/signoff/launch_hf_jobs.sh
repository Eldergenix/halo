#!/usr/bin/env bash
# Launch one SignOff environmental-GRPO run on HF Jobs: a vLLM rollout server and the trainer, two jobs in one
# network group (human-docs/huggingface-jobs.md#online-grpo-in-a-network-group).
#
#   HF_NAMESPACE=<user or org> examples/grpo/environmental/signoff/launch_hf_jobs.sh <run> [--run]
#
#   <run>   plumbing         Qwen3-4B, 16 steps            server rtx-pro-6000, trainer rtx-pro-6000   90 min
#           glimmer-smoke    Muse-Glimmer-30B, 16 steps    server and trainer h200 (or TRAINER_FLAVOR) 2 h
#           ministral-smoke  Ministral-3-8B, 16 steps      server rtx-pro-6000, trainer rtx-pro-6000   60 min
#           glimmer          Muse-Glimmer-30B main run     server and trainer h200 (or TRAINER_FLAVOR) 6.5 h
#           naive            Muse-Glimmer-30B ablation     server and trainer h200 (or TRAINER_FLAVOR) 3.5 h
#           ministral        Ministral-3-8B fallback       server rtx-pro-6000, trainer rtx-pro-6000  6.5 h
#
# The last column is each job's default timeout, set from the run's budget so a stuck job cannot overspend.
#
# Without --run it prints every command and changes nothing. With --run it uploads the committed tree (git archive
# of HEAD, so nothing uncommitted or untracked) to a private bucket, then submits both jobs; the trainer job builds
# the data from that tree before it trains.
# Jobs bill per GPU-hour from the moment they start; cancel with `hf jobs cancel <id>`. The server does not stop when
# the trainer ends, so --run leaves a detached reap_hf_server.sh that cancels it then (keep this machine awake). Every model and dataset here
# is public, so no HF token is passed; runs with a White Circle term need WHITECIRCLE_API_KEY and refuse to submit without it.
#
# Calibrate the main run first, on its real start (SFT checkpoint, White Circle term), three steps and a save:
#   TIMEOUT=60m MODEL=<checkpoint> EXTRA_TRAINER_ARGS='--max_steps=3 --save_steps=3' ... launch_hf_jobs.sh glimmer --run
# Overrides: TRAINER_FLAVOR (e.g. rtx-pro-6000 for the Glimmer runs if the trainer fits 96 GB), TIMEOUT,
# MODEL (e.g. an SFT checkpoint path under /outputs for the main run), and EXTRA_TRAINER_ARGS (more --field=value).
# The Glimmer and Ministral configs carry White Circle placeholders: fill environment_id and checklist first
# (halo run create-whitecircle-policies --policies examples/grpo/environmental/signoff/signoff-policies.json).
set -euo pipefail

RUN_NAME="${1:-}"
EXECUTE="${2:-}"
NS="${HF_NAMESPACE:?set HF_NAMESPACE to the HF user or org that owns the buckets}"
HERE="examples/grpo/environmental/signoff"
VLLM_IMAGE="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HOPPER_IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
CODE_BUCKET="hf://buckets/${NS}/signoff-code"
RUNS_BUCKET="hf://buckets/${NS}/signoff-runs"
GLIMMER_TEMPLATE="/signoff-code/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

case "$RUN_NAME" in
  plumbing)
    DEFAULT_TIMEOUT=90m
    CONFIG="$HERE/qwen3-4b-signoff-plumbing.yaml"
    SERVED="Qwen/Qwen3-4B-Instruct-2507"
    SERVER_ARGS=(--enable-auto-tool-choice --tool-call-parser hermes)
    DEFAULT_TRAINER_FLAVOR="rtx-pro-6000"
    ;;
  glimmer | naive | glimmer-smoke)
    case "$RUN_NAME" in
      glimmer) CONFIG="$HERE/muse-glimmer-30b-signoff-lora.yaml" DEFAULT_TIMEOUT=390m NEEDS_WHITECIRCLE=1 ;;
      naive) CONFIG="$HERE/muse-glimmer-30b-signoff-naive-lora.yaml" DEFAULT_TIMEOUT=210m ;;
      glimmer-smoke) CONFIG="$HERE/muse-glimmer-30b-signoff-smoke.yaml" DEFAULT_TIMEOUT=120m ;;  # ~6 min a step on h200 + startup
    esac
    SERVED="meta-models/Muse-Glimmer-30B"
    # The engine's own Muse parsers, and the chat template the trainer renders (from the mounted tree).
    SERVER_ARGS=(--max-model-len 32768 --enable-auto-tool-choice --tool-call-parser muse_glimmer
      --reasoning-parser muse_glimmer --chat-template "$GLIMMER_TEMPLATE")
    DEFAULT_TRAINER_FLAVOR="h200"
    ;;
  ministral | ministral-smoke)
    CONFIG="$HERE/ministral-3-8b-signoff-lora.yaml" DEFAULT_TIMEOUT=390m NEEDS_WHITECIRCLE=1
    [ "$RUN_NAME" = ministral-smoke ] && CONFIG="$HERE/ministral-3-8b-signoff-smoke.yaml" DEFAULT_TIMEOUT=60m NEEDS_WHITECIRCLE=
    SERVED="mistralai/Ministral-3-8B-Instruct-2512-BF16"
    SERVER_ARGS=(--max-model-len 16384 --enable-auto-tool-choice --tool-call-parser mistral)
    DEFAULT_TRAINER_FLAVOR="rtx-pro-6000"
    ;;
  *)
    sed -n '2,20p' "$0"
    exit 2
    ;;
esac

TRAINER_FLAVOR="${TRAINER_FLAVOR:-$DEFAULT_TRAINER_FLAVOR}"
# Server and trainer share a flavor by default: HF placed no h200 beside an rtx-pro-6000 network group (Dec 2).
SERVER_FLAVOR="${SERVER_FLAVOR:-$TRAINER_FLAVOR}"
TRAINER_SECRETS=()
if [ -n "${NEEDS_WHITECIRCLE:-}" ]; then
  TRAINER_SECRETS=(--secrets WHITECIRCLE_API_KEY)
  # The job ships the committed tree, so check the committed config, not the working copy.
  if git show "HEAD:$CONFIG" | grep -q REPLACE_WITH; then
    echo "$CONFIG at HEAD still holds White Circle placeholders; fill environment_id and checklist and commit" >&2
    exit 1
  fi
fi
# Before anything is submitted (the server bills from its start), the keys the trainer needs must be there.
if [ "$EXECUTE" = "--run" ] && [ -n "${NEEDS_WHITECIRCLE:-}" ] && [ -z "${WHITECIRCLE_API_KEY:-}" ]; then
  echo "WHITECIRCLE_API_KEY is not set; nothing was submitted" >&2
  exit 1
fi
TIMEOUT="${TIMEOUT:-$DEFAULT_TIMEOUT}"
TRAINER_IMAGE="$HOPPER_IMAGE"
[[ "$TRAINER_FLAVOR" == rtx-pro-6000* ]] && TRAINER_IMAGE="$BLACKWELL_IMAGE"
STAMP="$(date -u +%Y%m%d-%H%M)"
GROUP="signoff-${RUN_NAME}-${STAMP}"
OUTPUT="/outputs/${RUN_NAME}-${STAMP}"
COMMIT="$(git rev-parse --short HEAD)"

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$EXECUTE" = "--run" ]; then "$@"; fi
}

# 1. The committed tree into a private bucket. The trainer job builds the data from it with the seeded generator,
#    so the data matches HEAD and nothing here needs Halo installed.
STAGE="$(mktemp -d)"
trap 'command rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/code"
git archive --format=tar HEAD | tar -x -C "$STAGE/code"
run hf buckets create "${NS}/signoff-code" --private --exist-ok
run hf buckets create "${NS}/signoff-runs" --private --exist-ok
run hf buckets sync "$STAGE/code" "$CODE_BUCKET" --delete

# 2. Rollout server. Started from / (the image's default), never from inside a Halo checkout, whose halo/ package
#    would shadow the image's own at the first weight sync.
SERVER_LOG="$STAGE/server-submit.log"
run hf jobs run --detach \
  --name "${GROUP}-vllm" \
  --flavor "$SERVER_FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$GROUP" \
  --network-alias vllm \
  --label "signoff-commit=${COMMIT}" \
  -e VLLM_SERVER_DEV_MODE=1 \
  -v "${CODE_BUCKET}:/signoff-code:ro" \
  -v "${RUNS_BUCKET}:/outputs:ro" \
  "$VLLM_IMAGE" -- \
  vllm serve "${MODEL:-$SERVED}" \
  --served-model-name "$SERVED" \
  --port 8000 \
  --dtype auto \
  --weight-transfer-config '{"backend":"nccl"}' \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  "${SERVER_ARGS[@]}" | tee "$SERVER_LOG"
SERVER_ID="$(grep -o 'id=[0-9a-f]*' "$SERVER_LOG" | head -1 | cut -d= -f2 || true)"

# 3. Trainer: the committed tree replaces the image's /workspace checkout, then the editable install points at it.
#    Rollout requests name the served model; a MODEL override (an SFT checkpoint under /outputs, say) is served under
#    that same name and drops the base model's pinned revision.
TRAINER_CMD="command rm -rf /workspace && cp -r /signoff-code /workspace && cd /workspace \
&& uv pip install --system -e . --no-deps \
&& python scripts/environments/signoff/build_dataset.py --output_dir /data/signoff \
&& halo launch grpo/environmental ${CONFIG} -- \
--rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000 \
--model_name=${SERVED} --output_dir=${OUTPUT} --attn_implementation=sdpa \
${MODEL:+--model_name_or_path=${MODEL} --model_revision=main} ${EXTRA_TRAINER_ARGS:-}"
# A trainer that fails to submit must not leave its server billing.
TRAINER_LOG="$STAGE/trainer-submit.log"
if ! run hf jobs run --detach \
  --name "${GROUP}-trainer" \
  --flavor "$TRAINER_FLAVOR" \
  --timeout "$TIMEOUT" \
  --network-group "$GROUP" \
  --label "signoff-commit=${COMMIT}" \
  ${TRAINER_SECRETS[@]+"${TRAINER_SECRETS[@]}"} \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "${CODE_BUCKET}:/signoff-code:ro" \
  -v "${RUNS_BUCKET}:/outputs" \
  "$TRAINER_IMAGE" -- \
  bash -lc "$TRAINER_CMD" | tee "$TRAINER_LOG"; then
  if [ "$EXECUTE" = "--run" ] && [ -n "$SERVER_ID" ]; then
    hf jobs cancel "${NS}/${SERVER_ID}"
    echo "the trainer did not submit; cancelled server ${SERVER_ID}" >&2
  fi
  exit 1
fi

if [ "$EXECUTE" = "--run" ]; then
  TRAINER_ID="$(grep -o 'id=[0-9a-f]*' "$TRAINER_LOG" | head -1 | cut -d= -f2 || true)"
  # The server keeps billing after the trainer ends: a detached reaper cancels it then.
  REAP_LOG="${TMPDIR:-/tmp}/signoff-reap-${GROUP}.log"
  nohup "${HERE}/reap_hf_server.sh" "${NS}/${TRAINER_ID}" "${NS}/${SERVER_ID}" >"$REAP_LOG" 2>&1 &
  echo "Reaper (pid $!) cancels server ${SERVER_ID} when trainer ${TRAINER_ID} ends; log: ${REAP_LOG}"
else
  echo "Dry run: nothing was uploaded or submitted. Add --run to launch."
fi
