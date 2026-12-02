#!/usr/bin/env bash
# Cancel a SignOff run's vLLM server once its trainer job ends. The server job does not stop on its own: it bills
# until its timeout after the trainer finishes. launch_hf_jobs.sh prints this command after it submits both jobs.
#
#   examples/grpo/environmental/signoff/reap_hf_server.sh <namespace>/<trainer id> <namespace>/<server id>
#
# Polls the trainer's stage once a minute; on any end state (COMPLETED, ERROR, CANCELED, ...) it cancels the server.
set -euo pipefail

TRAINER="${1:?trainer job, as <namespace>/<id>}"
SERVER="${2:?server job, as <namespace>/<id>}"
while true; do
  STAGE="$(hf jobs inspect "$TRAINER" 2>/dev/null | grep -o "'stage': '[A-Z_]*'" | head -1 | cut -d"'" -f4 || true)"
  case "$STAGE" in
    RUNNING | SCHEDULING | "") sleep 60 ;;
    *)
      echo "trainer ${TRAINER} ended (${STAGE}); cancelling server ${SERVER}"
      hf jobs cancel "$SERVER"
      exit 0
      ;;
  esac
done
