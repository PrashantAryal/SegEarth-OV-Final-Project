#!/usr/bin/env bash
# Render clean RAMP/Cox's Bazar figures from existing saved predictions.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source_dir="results/cox_bazar/n500_selected_examples"
out_dir="results/cox_bazar/n500_clean_examples"
if [ -e "$out_dir" ] || [ -L "$out_dir" ]; then
  echo "STOP: $out_dir already exists; refusing to overwrite it." >&2
  exit 1
fi

python tools/render_cox_clean_examples.py \
  --source-dir "$source_dir" \
  --out-dir "$out_dir"
