#!/usr/bin/env bash
# Prompt-template sensitivity with all model and dataset settings held fixed.
# The existing default runs are the baseline using the OpenAI 80-template
# ImageNet ensemble. This script tests three single-template alternatives.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

# Use one GPU by default so shared GPUs are never oversubscribed. Provide a
# comma-separated set of verified-idle physical GPU IDs, e.g. GPUS=1,2,3, to
# start one sequential worker per GPU.
IFS=',' read -r -a gpu_ids <<< "${GPUS:-1}"

declare -a configs=(
  configs/experiments/cfg_oem_prompt_generic.py
  configs/experiments/cfg_oem_prompt_aerial.py
  configs/experiments/cfg_oem_prompt_satellite.py
  configs/experiments/cfg_whu_prompt_generic.py
  configs/experiments/cfg_whu_prompt_aerial.py
  configs/experiments/cfg_whu_prompt_satellite.py
  configs/experiments/cfg_chn6_prompt_generic.py
  configs/experiments/cfg_chn6_prompt_aerial.py
  configs/experiments/cfg_chn6_prompt_satellite.py
)
declare -a names=(
  oem_generic oem_aerial oem_satellite
  whu_generic whu_aerial whu_satellite
  chn6_generic chn6_aerial chn6_satellite
)

run_one() {
  local gpu="$1"
  local config="$2"
  local name="$3"
  local work_dir="results/prompt_sensitivity/$name"
  mkdir -p "$work_dir"
  echo "Launching $name on physical GPU $gpu"
  if CUDA_VISIBLE_DEVICES="$gpu" python eval.py \
    --config "$config" \
    --work-dir "$work_dir" \
    >"$work_dir/console.log" 2>&1; then
    echo "Completed: $name"
    return 0
  fi
  echo "FAILED: $name (see $work_dir/console.log)" >&2
  return 1
}

worker() {
  local gpu="$1"
  local start_index="$2"
  local step="$3"
  local status=0
  local i
  for ((i=start_index; i<${#names[@]}; i+=step)); do
    run_one "$gpu" "${configs[$i]}" "${names[$i]}" || status=1
  done
  return "$status"
}

declare -a worker_pids=()
for i in "${!gpu_ids[@]}"; do
  worker "${gpu_ids[$i]}" "$i" "${#gpu_ids[@]}" &
  worker_pids+=("$!")
done

status=0
for i in "${!worker_pids[@]}"; do
  if ! wait "${worker_pids[$i]}"; then
    status=1
  fi
done
exit "$status"
