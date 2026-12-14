#!/usr/bin/env bash
# Existing full baselines supply |lambda|=0.3. Evaluate the remaining values.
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
  configs/experiments/cfg_wbs_si_lambda_00.py configs/experiments/cfg_wbs_si_lambda_01.py
  configs/experiments/cfg_wbs_si_lambda_02.py configs/experiments/cfg_wbs_si_lambda_04.py
  configs/experiments/cfg_wbs_si_lambda_05.py configs/experiments/cfg_loveda_lambda_00.py
  configs/experiments/cfg_loveda_lambda_01.py configs/experiments/cfg_loveda_lambda_02.py
  configs/experiments/cfg_loveda_lambda_04.py configs/experiments/cfg_loveda_lambda_05.py
)
declare -a names=(
  wbs_si_lambda_00 wbs_si_lambda_01 wbs_si_lambda_02 wbs_si_lambda_04 wbs_si_lambda_05
  loveda_lambda_00 loveda_lambda_01 loveda_lambda_02 loveda_lambda_04 loveda_lambda_05
)
if [ "${#gpu_ids[@]}" -eq 0 ]; then echo "STOP: no GPUs supplied." >&2; exit 2; fi
for name in "${names[@]}"; do
  if [ -e "results/lambda_sweep/$name/results.txt" ]; then echo "STOP: duplicate result for $name." >&2; exit 2; fi
done

run_one() {
  local gpu="$1" config="$2" name="$3" work_dir="results/lambda_sweep/$3"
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
  local gpu="$1" start="$2" step="$3" status=0 i
  for ((i=start; i<${#names[@]}; i+=step)); do
    run_one "$gpu" "${configs[$i]}" "${names[$i]}" || status=1
  done
  return "$status"
}
declare -a pids=()
for i in "${!gpu_ids[@]}"; do worker "${gpu_ids[$i]}" "$i" "${#gpu_ids[@]}" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
