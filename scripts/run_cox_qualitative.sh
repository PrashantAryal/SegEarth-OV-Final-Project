#!/usr/bin/env bash
# Re-evaluate the fixed Cox's Bazar subset while exporting MMSeg qualitative
# overlays.  The benchmark result is written to a separate work directory.
set -euo pipefail

GPU="${1:-1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

work_dir="results/cox_bazar/n500_qualitative"
show_dir="$work_dir/visualizations"
if [ -e "$work_dir/results.txt" ]; then
  echo "STOP: $work_dir/results.txt already exists; refusing to append a duplicate result." >&2
  exit 1
fi

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$work_dir"

echo "Launching Cox's Bazar qualitative export on physical GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" python eval.py \
  --config configs/cfg_ramp_coxs_bazar_n500.py \
  --work-dir "$work_dir" \
  --show-dir "$show_dir" \
  >"$work_dir/console.log" 2>&1
echo "Completed Cox's Bazar qualitative export"
