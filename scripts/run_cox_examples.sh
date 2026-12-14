#!/usr/bin/env bash
# Export Cox's Bazar prediction masks and seven two-panel qualitative figures.
set -euo pipefail

GPU="${1:-1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

work_dir="results/cox_bazar/n500_selected_examples"
if [ -e "$work_dir" ]; then
  echo "STOP: $work_dir already exists; refusing to overwrite it." >&2
  exit 1
fi

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

echo "Launching Cox's Bazar prediction and figure export on physical GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" python tools/export_cox_examples.py \
  --config configs/cfg_ramp_coxs_bazar_n500.py \
  --work-dir "$work_dir" \
  >"results/cox_bazar/n500_selected_examples.console.log" 2>&1
echo "Completed Cox's Bazar prediction and figure export"
