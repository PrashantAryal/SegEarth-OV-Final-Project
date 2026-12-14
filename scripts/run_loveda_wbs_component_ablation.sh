#!/usr/bin/env bash
# Full baselines already exist. Evaluate the three missing component settings
# for CHN6-CUG, LoveDA, and WBS-SI with all other settings unchanged.
# The launcher supports four or more GPUs. With four GPUs it balances the
# longer LoveDA runs against the shorter WBS-SI and CHN6-CUG jobs.
set -u -o pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"
export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

IFS=',' read -r -a gpu_ids <<< "${GPUS:-2,3,4,5,6,7}"
declare -a configs=(
  configs/experiments/cfg_loveda_vanilla.py
  configs/experiments/cfg_loveda_simfeat_only.py
  configs/experiments/cfg_loveda_bias_only.py
  configs/experiments/cfg_wbs_si_vanilla.py
  configs/experiments/cfg_wbs_si_simfeat_only.py
  configs/experiments/cfg_wbs_si_bias_only.py
  configs/experiments/cfg_chn6_vanilla.py
  configs/experiments/cfg_chn6_simfeat_only.py
  configs/experiments/cfg_chn6_bias_only.py
)
declare -a names=(
  loveda_vanilla loveda_simfeat_only loveda_bias_only
  wbs_si_vanilla wbs_si_simfeat_only wbs_si_bias_only
  chn6_vanilla chn6_simfeat_only chn6_bias_only
)

if [ "${#gpu_ids[@]}" -lt 4 ]; then
  echo "STOP: provide at least four idle GPUs via GPUS." >&2
  exit 2
fi
for name in "${names[@]}"; do
  if [ -e "results/component_ablation/$name/results.txt" ]; then
    echo "STOP: results/component_ablation/$name/results.txt already exists." >&2
    exit 2
  fi
done

run_one() {
  local gpu="$1"
  local config="$2"
  local name="$3"
  local work_dir="results/component_ablation/$name"
  mkdir -p "$work_dir"
  echo "Launching $name on physical GPU $gpu"
  if CUDA_VISIBLE_DEVICES="$gpu" python eval.py --config "$config" --work-dir "$work_dir" >"$work_dir/console.log" 2>&1; then
    echo "Completed: $name"
    return 0
  fi
  echo "FAILED: $name (see $work_dir/console.log)" >&2
  return 1
}

worker() {
  local gpu="$1"
  shift
  local status=0
  while [ "$#" -gt 0 ]; do
    run_one "$gpu" "$1" "$2" || status=1
    shift 2
  done
  return "$status"
}

# This static four-worker schedule keeps the total work balanced without
# sharing a GPU between concurrent Python processes:
#   GPU 0: LoveDA vanilla, CHN6 vanilla
#   GPU 1: LoveDA SimFeatUp-only, CHN6 SimFeatUp-only
#   GPU 2: WBS-SI vanilla, WBS-SI bias-only, LoveDA bias-only
#   GPU 3: WBS-SI SimFeatUp-only, CHN6 bias-only
worker "${gpu_ids[0]}" "${configs[0]}" "${names[0]}" "${configs[6]}" "${names[6]}" & pid0=$!
worker "${gpu_ids[1]}" "${configs[1]}" "${names[1]}" "${configs[7]}" "${names[7]}" & pid1=$!
worker "${gpu_ids[2]}" "${configs[3]}" "${names[3]}" "${configs[5]}" "${names[5]}" "${configs[2]}" "${names[2]}" & pid2=$!
worker "${gpu_ids[3]}" "${configs[4]}" "${names[4]}" "${configs[8]}" "${names[8]}" & pid3=$!

declare -a pids=("$pid0" "$pid1" "$pid2" "$pid3")
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
