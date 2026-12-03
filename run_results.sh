#!/usr/bin/env bash
set -euo pipefail
TASK=${1:-binary}
case "$TASK" in binary|multiclass|regression|survival) ;; *) echo "Choose binary, multiclass, regression or survival" >&2; exit 2 ;; esac
python -m cft.cli benchmark --config "configs/benchmarks/$TASK.yaml" --skip-existing
