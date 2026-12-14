#!/usr/bin/env bash
# CPU-only: split the seven saved Cox prediction examples into raw and overlay PNGs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source_dir="results/cox_bazar/n500_selected_examples"
out_dir="results/cox_bazar/n500_prediction_assets"
if [ -e "$out_dir" ] || [ -L "$out_dir" ]; then
  echo "STOP: $out_dir already exists; refusing to overwrite it." >&2
  exit 1
fi

python tools/extract_cox_prediction_assets.py \
  --source-dir "$source_dir" \
  --out-dir "$out_dir"
