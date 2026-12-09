#!/usr/bin/env bash
# Step 0: build the unit table and the transition table, then verify the counts.
# Run from the repo root. Uses the active Python unless FORKWORLD_PYTHON names
# the interpreter of the forkworld environment.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli build-tables --config "$CONFIG"
"$PY" scripts/verify_counts.py --config "$CONFIG"
