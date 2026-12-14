#!/usr/bin/env bash
# Complete the CHN6-CUG global-bias sensitivity study.  The existing full
# baseline supplies |lambda|=0.3, so this script evaluates the five missing
# magnitudes sequentially on one explicitly chosen physical GPU.
set -euo pipefail

GPU="${1:-1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

declare -a configs=(
  cfg_chn6_lambda_00.py
  cfg_chn6_lambda_01.py
  cfg_chn6_lambda_02.py
  cfg_chn6_lambda_04.py
  cfg_chn6_lambda_05.py
)
declare -a names=(
  chn6_lambda_00
  chn6_lambda_01
  chn6_lambda_02
  chn6_lambda_04
  chn6_lambda_05
)

for i in "${!configs[@]}"; do
  work_dir="results/chn6_lambda_sweep/${names[$i]}"
  if [ -e "$work_dir/results.txt" ]; then
    echo "STOP: $work_dir/results.txt already exists; refusing to append a duplicate result." >&2
    exit 1
  fi
  mkdir -p "$work_dir"
  echo "Launching ${names[$i]} on physical GPU $GPU"
  CUDA_VISIBLE_DEVICES="$GPU" python eval.py \
    --config "configs/experiments/${configs[$i]}" \
    --work-dir "$work_dir" \
    >"$work_dir/console.log" 2>&1
  echo "Completed: ${names[$i]}"
done
