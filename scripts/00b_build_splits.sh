#!/usr/bin/env bash
# Step 0b: build the splits manifest from the unit table and check the counts.
# Run from the repo root after scripts/00_build_tables.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli build-splits --config "$CONFIG"
