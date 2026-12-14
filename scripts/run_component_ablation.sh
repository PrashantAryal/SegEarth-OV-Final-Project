#!/usr/bin/env bash
# Run the seven missing jobs in the component ablation. The OpenEarthMap
# full-model baseline is already available at mIoU 39.74.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

# Keep downloads and temporary files off the small root filesystem. The
# standalone CUDA toolkit is build-only; its libraries must not override the
# PyTorch CUDA/cuDNN runtime during inference.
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
  local work_dir="results/component_ablation/$name"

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

# GPU 0 is intentionally left free because it already has other users' jobs.
launch 1 configs/experiments/cfg_oem_vanilla.py      oem_vanilla
launch 2 configs/experiments/cfg_oem_simfeat_only.py oem_simfeat_only
launch 3 configs/experiments/cfg_oem_bias_only.py    oem_bias_only
launch 4 configs/cfg_whu_aerial.py                   whu_full
launch 5 configs/experiments/cfg_whu_vanilla.py      whu_vanilla
launch 6 configs/experiments/cfg_whu_simfeat_only.py whu_simfeat_only
launch 7 configs/experiments/cfg_whu_bias_only.py    whu_bias_only

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "Completed: ${names[$i]}"
  else
    echo "FAILED: ${names[$i]} (see results/component_ablation/${names[$i]}/console.log)" >&2
    status=1
  fi
done

exit "$status"
