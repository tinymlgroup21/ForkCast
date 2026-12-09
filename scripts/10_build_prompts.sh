#!/usr/bin/env bash
# Step 10: write the few-shot prompts of heldout_seed for review. No model is run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
"$PY" -m forkcast_eval.cli build-prompts --config "$CONFIG" --split heldout_seed
