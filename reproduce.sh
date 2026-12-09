#!/usr/bin/env bash
# One-click CPU reproduction script for ForkCast published results.
# Runs with Python 3.9+ standard library only (no GPU or internet needed).
#
# Usage:
#   bash reproduce.sh               # verify checksums + recompute all tables
#   bash reproduce.sh --check-only  # verify CSV SHA256 checksums only
#   bash reproduce.sh --plots       # also write summary SVG plots to reproduced/

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 not found. Set PYTHON_BIN=/path/to/python3." >&2
  exit 1
fi

echo "[ForkCast] Repository root: $ROOT_DIR"
echo "[ForkCast] Python: $("$PYTHON_BIN" --version)"

if [[ -f "results/CHECKSUMS.sha256" ]]; then
  echo "[ForkCast] Verifying SHA256 checksums of published CSV files..."
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c results/CHECKSUMS.sha256
  else
    "$PYTHON_BIN" scripts/reproduce_summary.py --verify-checksums
  fi
else
  echo "[ForkCast] Warning: results/CHECKSUMS.sha256 not found; skipping checksum check."
fi

for arg in "$@"; do
  if [[ "$arg" == "--check-only" ]]; then
    echo "[ForkCast] Checksum verification complete."
    exit 0
  fi
done

echo "[ForkCast] Recomputing tables from published per-unit CSVs..."
"$PYTHON_BIN" scripts/reproduce_summary.py --out reproduced "$@"

echo "[ForkCast] Done. Generated files:"
ls -lh reproduced/
