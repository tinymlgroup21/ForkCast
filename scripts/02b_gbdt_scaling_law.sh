#!/usr/bin/env bash
# Step 2b: GBDT (and its three variants for step 4) and the scaling laws on
# every development split and fold, then table T2. Folds run as parallel
# processes, one LightGBM thread each.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
export CONFIG
JOBS="${JOBS:-12}"
SPLITS="heldout_seed new_programs new_programs_other heldout_stage heldout_stage_b heldout_size new_family"
jobs_file="$(mktemp)"
for m in gbdt gbdt:reduced gbdt:with_history gbdt:reduced:with_history; do
  for s in $SPLITS; do echo "$m $s all" >> "$jobs_file"; done
  for k in 1 2 3 4 5 6; do echo "$m loso seed$k" >> "$jobs_file"; done
done
xargs -P "$JOBS" -L 1 sh -c '"$0" -m forkcast_eval.cli fit-predict --config "$CONFIG" --method "$1" --split "$2" --fold "$3" > /dev/null' "$PY" < "$jobs_file"
rm -f "$jobs_file"
"$PY" -m forkcast_eval.cli fit-predict --config "$CONFIG" --method scaling_law --split "heldout_seed,loso,new_programs,new_programs_other,heldout_stage,heldout_stage_b,heldout_size,new_family"
"$PY" -m forkcast_eval.cli table --config "$CONFIG" --table T2
