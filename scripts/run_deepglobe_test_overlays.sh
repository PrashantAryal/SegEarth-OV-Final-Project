#!/usr/bin/env bash
# Export separate raw RGB and filled semantic prediction overlays for selected
# unlabelled DeepGlobe test images. No IoU is emitted: masks are not public.
set -euo pipefail

GPU="${1:-2}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

WORK_DIR="results/deepglobe/test_prediction_assets"
if [ -e "$WORK_DIR" ] || [ -L "$WORK_DIR" ]; then
  echo "STOP: $WORK_DIR already exists; refusing to overwrite it." >&2
  exit 1
fi

export HOME="$PROJECT_ROOT/caches/home"
export XDG_CACHE_HOME="$PROJECT_ROOT/caches/xdg"
export HF_HOME="$PROJECT_ROOT/caches/huggingface"
export TORCH_HOME="$PROJECT_ROOT/caches/torch"
unset LD_LIBRARY_PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

echo "Launching unlabelled DeepGlobe test-overlay export on physical GPU $GPU"
CUDA_VISIBLE_DEVICES="$GPU" python tools/export_deepglobe_test_overlays.py \
  --config configs/cfg_deepglobe_landcover_train803.py \
  --work-dir "$WORK_DIR" \
  --style transparent \
  --alpha 0.48 \
  --images \
    data/DeepGlobe-LandCover/extracted/test/220639_sat.jpg \
    data/DeepGlobe-LandCover/extracted/test/100877_sat.jpg \
    data/DeepGlobe-LandCover/extracted/test/422342_sat.jpg \
    data/DeepGlobe-LandCover/extracted/test/635741_sat.jpg \
    data/DeepGlobe-LandCover/extracted/test/818398_sat.jpg \
  >"results/deepglobe/test_prediction_overlays.console.log" 2>&1
echo "Completed unlabelled DeepGlobe test-overlay export"
