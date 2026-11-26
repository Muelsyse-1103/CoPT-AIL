#!/usr/bin/env bash
set -euo pipefail
TASK_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$TASK_PROJECT"
TASK_ACTION="${1:-check}"
TASK_OUTPUT="${2:-$TASK_PROJECT/runs/csil_reference_20261103}"
if (( $# >= 2 )); then shift 2; else shift "$#"; fi
TASK_PYTHON="${PYTHON_BIN:-python}"
TASK_ARGS=(scripts/run_csil_reference.py --output "$TASK_OUTPUT")
mkdir -p "$(dirname "$TASK_OUTPUT")"
case "$TASK_ACTION" in
  check)
    "$TASK_PYTHON" -B -u "${TASK_ARGS[@]}" --check-only "$@" 2>&1 | tee "$TASK_OUTPUT.check.log"
    ;;
  bc|rl|all)
    TASK_ARGS+=(--phase "$TASK_ACTION")
    if [[ -f "$TASK_OUTPUT/plan.json" ]]; then TASK_ARGS+=(--resume); fi
    "$TASK_PYTHON" -B -u "${TASK_ARGS[@]}" "$@" 2>&1 | tee -a "$TASK_OUTPUT.$TASK_ACTION.console.log"
    ;;
  *)
    echo 'Usage: run_csil_reference.sh {check|bc|rl|all} OUTPUT [extra Python arguments]' >&2
    exit 2
    ;;
esac
