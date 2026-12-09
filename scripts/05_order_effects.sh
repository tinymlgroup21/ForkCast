#!/usr/bin/env bash
# Step 5: table(s) T5 T5b.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T5
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T5b
