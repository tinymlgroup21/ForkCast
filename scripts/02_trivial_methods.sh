#!/usr/bin/env bash
# Step 2a: methods 1 to 3 (parent_copy, program_mean, action_mean, lookup) on
# every development split and fold, then table T2.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
SPLITS="heldout_seed,loso,new_programs,new_programs_other,heldout_stage,heldout_stage_b,heldout_size,new_family"
for m in parent_copy program_mean action_mean lookup; do
  "$PY" -m forkcast_eval.cli fit-predict --config "$CONFIG" --method "$m" --split "$SPLITS"
done
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T2
