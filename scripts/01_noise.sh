#!/usr/bin/env bash
# Step 1: noise floor from replicate pairs, then tables T1 and T1b.
# Run from the repo root after scripts/00b_build_splits.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli noise --config "$CONFIG"
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T1
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T1b
