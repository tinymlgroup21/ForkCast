#!/usr/bin/env bash
# Methods 1 to 5 on every development split and fold, in the order of the build.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/02_trivial_methods.sh
bash scripts/02b_gbdt_scaling_law.sh
