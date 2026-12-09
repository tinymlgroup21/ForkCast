#!/usr/bin/env bash
# The CPU methods on the derived few-shot splits (configs/v3_fewshot.yaml): one
# process per method and split, one LightGBM thread each, GBDT first because it
# takes longest. Run after scripts/fewshot/make_splits.py write and the
# build-tables, build-splits and noise commands of the few-shot config.
# Usage, from anywhere:  bash scripts/fewshot/run_cpu.sh
# Settings: FORKWORLD_PYTHON (default python), JOBS (default 12), METHODS, SPLITS.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/v3_fewshot.yaml}"
export CONFIG
JOBS="${JOBS:-12}"
METHODS="${METHODS:-gbdt parent_copy program_mean action_mean lookup scaling_law}"
if [ -z "${SPLITS:-}" ]; then
  SPLITS=""
  for b in new_family heldout_stage heldout_size; do
    for k in 0 1 2 4 8; do SPLITS="$SPLITS ${b}_k$k"; done
  done
fi
jobs_file="$(mktemp)"
for m in $METHODS; do
  for s in $SPLITS; do echo "$m $s" >> "$jobs_file"; done
done
mkdir -p results/v3_fewshot/logs
xargs -P "$JOBS" -L 1 sh -c 'echo "start $1 $2 $(date +%T)"; "$0" -I -m forkcast_eval.cli fit-predict --config "$CONFIG" --method "$1" --split "$2" --skip-existing > "results/v3_fewshot/logs/fit_$(echo "$1" | tr : _)_$2.log" 2>&1 && echo "done  $1 $2 $(date +%T)"' "$PY" < "$jobs_file"
rm -f "$jobs_file"
