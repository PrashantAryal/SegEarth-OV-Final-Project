#!/usr/bin/env bash
# Evaluate the three CHN6-CUG preprocessing variants. Supply GPUS=1 for safe
# sequential execution, or three currently idle GPU IDs (e.g. GPUS=1,2,3) to
# run the three variants concurrently.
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

IFS=',' read -r -a gpu_ids <<< "${GPUS:-1}"
if [ "${#gpu_ids[@]}" -ne 1 ] && [ "${#gpu_ids[@]}" -ne 3 ]; then
  echo 'Set GPUS to one idle GPU ID or exactly three comma-separated idle GPU IDs.' >&2
  exit 2
fi

declare -a configs=(
  configs/experiments/cfg_chn6_percentile.py
  configs/experiments/cfg_chn6_clahe.py
  configs/experiments/cfg_chn6_gamma08.py
)
declare -a names=(chn6_percentile chn6_clahe chn6_gamma08)

run_one() {
  local gpu="$1"
  local config="$2"
  local name="$3"
  local work_dir="results/preprocessing/$name"
  mkdir -p "$work_dir"
  echo "Launching $name on physical GPU $gpu"
  CUDA_VISIBLE_DEVICES="$gpu" python eval.py \
    --config "$config" \
    --work-dir "$work_dir" \
    >"$work_dir/console.log" 2>&1
}

if [ "${#gpu_ids[@]}" -eq 1 ]; then
  for i in 0 1 2; do
    run_one "${gpu_ids[0]}" "${configs[$i]}" "${names[$i]}"
    echo "Completed: ${names[$i]}"
  done
else
  declare -a pids=()
  for i in 0 1 2; do
    (
      run_one "${gpu_ids[$i]}" "${configs[$i]}" "${names[$i]}"
    ) &
    pids+=("$!")
  done
  status=0
  for i in 0 1 2; do
    if wait "${pids[$i]}"; then
      echo "Completed: ${names[$i]}"
    else
      echo "FAILED: ${names[$i]} (see results/preprocessing/${names[$i]}/console.log)" >&2
      status=1
    fi
  done
  exit "$status"
fi
