#!/usr/bin/env bash
# Evaluate three fixed, label-free image preprocessing methods. The no-op
# baselines are the completed full-model runs: OEM 39.74, WHU 68.96 mIoU.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

declare -a pids=()
declare -a names=()

launch() {
  local gpu="$1"
  local config="$2"
  local name="$3"
  local work_dir="results/preprocessing/$name"
  mkdir -p "$work_dir"
  echo "Launching $name on physical GPU $gpu"
  (
    CUDA_VISIBLE_DEVICES="$gpu" python eval.py \
      --config "$config" \
      --work-dir "$work_dir" \
      >"$work_dir/console.log" 2>&1
  ) &
  pids+=("$!")
  names+=("$name")
}

launch 1 configs/experiments/cfg_oem_percentile.py oem_percentile
launch 2 configs/experiments/cfg_oem_clahe.py      oem_clahe
launch 3 configs/experiments/cfg_oem_gamma08.py    oem_gamma08
launch 4 configs/experiments/cfg_whu_percentile.py whu_percentile
launch 5 configs/experiments/cfg_whu_clahe.py      whu_clahe
launch 6 configs/experiments/cfg_whu_gamma08.py    whu_gamma08

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "Completed: ${names[$i]}"
  else
    echo "FAILED: ${names[$i]} (see results/preprocessing/${names[$i]}/console.log)" >&2
    status=1
  fi
done

exit "$status"
