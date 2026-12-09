#!/usr/bin/env bash
# Step 8: table(s) T8.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T8
