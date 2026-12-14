#!/usr/bin/env bash
# Measure bias-removal sensitivity. Existing ablation results supply lambda
# magnitudes 0.0 and 0.3, so this script runs only the eight missing points.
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
  local work_dir="results/lambda_sweep/$name"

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

report_wait() {
  local index="$1"
  if wait "${pids[$index]}"; then
    echo "Completed: ${names[$index]}"
  else
    echo "FAILED: ${names[$index]} (see results/lambda_sweep/${names[$index]}/console.log)" >&2
    return 1
  fi
}

# GPU 0 remains untouched. Start seven jobs; as soon as the short OEM lambda
# 0.1 job releases GPU 1, use it for the final WHU lambda 0.5 job.
launch 1 configs/experiments/cfg_oem_lambda_01.py oem_lambda_01
launch 2 configs/experiments/cfg_oem_lambda_02.py oem_lambda_02
launch 3 configs/experiments/cfg_oem_lambda_04.py oem_lambda_04
launch 4 configs/experiments/cfg_oem_lambda_05.py oem_lambda_05
launch 5 configs/experiments/cfg_whu_lambda_01.py whu_lambda_01
launch 6 configs/experiments/cfg_whu_lambda_02.py whu_lambda_02
launch 7 configs/experiments/cfg_whu_lambda_04.py whu_lambda_04

status=0
report_wait 0 || status=1
launch 1 configs/experiments/cfg_whu_lambda_05.py whu_lambda_05

for i in "${!pids[@]}"; do
  if [ "$i" -ne 0 ]; then
    report_wait "$i" || status=1
  fi
done

exit "$status"
