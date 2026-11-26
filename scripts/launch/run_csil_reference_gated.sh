#!/usr/bin/env bash
# RL phase behind the reward ranking gate. Exit 3 means at least one requested arm was blocked.
set -euo pipefail
TASK_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$TASK_PROJECT"
if (( $# < 1 )); then
  echo 'Usage: run_csil_reference_gated.sh OUTPUT [extra Python arguments]' >&2
  exit 2
fi
TASK_OUTPUT="$1"
shift
TASK_PYTHON="${PYTHON_BIN:-python}"
TASK_ARGS=(scripts/run_csil_reference_gated.py --output "$TASK_OUTPUT" --phase rl)
if [[ -f "$TASK_OUTPUT/plan.json" ]]; then TASK_ARGS+=(--resume); fi
"$TASK_PYTHON" -B -u "${TASK_ARGS[@]}" "$@" 2>&1 | tee -a "$TASK_OUTPUT.rl.console.log"
