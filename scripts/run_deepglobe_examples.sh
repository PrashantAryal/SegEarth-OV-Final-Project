#!/usr/bin/env bash
# Export 5--8 clean DeepGlobe RGB/prediction figure pairs.
set -euo pipefail

GPU="${1:-2}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

work_dir="results/deepglobe/qualitative_examples"
if [ -e "$work_dir" ] || [ -L "$work_dir" ]; then
  echo "STOP: $work_dir already exists; refusing to overwrite it." >&2
  exit 1
fi

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

echo "Launching DeepGlobe qualitative export on physical GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" python tools/export_deepglobe_examples.py \
  --config configs/cfg_deepglobe_landcover_train803.py \
  --work-dir "$work_dir" \
  >"results/deepglobe/qualitative_examples.console.log" 2>&1
echo "Completed DeepGlobe qualitative export"
