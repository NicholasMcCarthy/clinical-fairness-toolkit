#!/usr/bin/env bash
set -euo pipefail
# One task per invocation; a YAML path can also be supplied.
TASK_OR_CONFIG=${1:-binary}
case "$TASK_OR_CONFIG" in binary|multiclass|regression|survival) CONFIG_PATH="configs/benchmarks/$TASK_OR_CONFIG.yaml" ;; *) CONFIG_PATH="$TASK_OR_CONFIG" ;; esac
python -m cft.cli benchmark --config "$CONFIG_PATH"
