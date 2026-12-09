#!/usr/bin/env bash
# Step 4: table(s) T4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T4
