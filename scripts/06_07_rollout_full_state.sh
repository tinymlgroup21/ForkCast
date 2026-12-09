#!/usr/bin/env bash
# Steps 6 and 7: gbdt with the one-step and full-state models on heldout_seed
# and the six loso folds, then tables T6 and T7. Each split and fold runs as its
# own process with one LightGBM thread; a run takes about an hour.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FORKWORLD_PYTHON:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
export CONFIG
JOBS="${JOBS:-7}"
jobs_file="$(mktemp)"
echo "heldout_seed all" >> "$jobs_file"
for k in 1 2 3 4 5 6; do echo "loso seed$k" >> "$jobs_file"; done
xargs -P "$JOBS" -L 1 sh -c '"$0" - "$1" "$2" <<PYEOF
import sys
from forkcast_eval.config import load_config
from forkcast_eval.methods.base import run_method
config = load_config(__import__("os").environ.get("CONFIG", "configs/default.yaml"))
config["methods"] = {"gbdt": {**config.get("methods", {}).get("gbdt", {}), "full_state": True, "one_step": True}}
run_method(config, "gbdt", sys.argv[1], sys.argv[2])
PYEOF' "$PY" < "$jobs_file"
rm -f "$jobs_file"
for t in T6 T7 T2 T3 T8; do "$PY" -m forkcast_eval.cli table --config "$CONFIG" --table "$t"; done
