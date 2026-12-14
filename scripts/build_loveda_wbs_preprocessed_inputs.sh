#!/usr/bin/env bash
# Build label-free, preprocessed image trees for LoveDA and WBS-SI.
# Labels and the original image trees are never modified.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

build() {
  local method="$1"
  local source="$2"
  local output="$3"
  python tools/preprocess_images.py --method "$method" --input "$source" --output "$output"
}

for method in percentile clahe gamma08; do
  build "$method" data/LoveDA/img_dir/val \
    "data/preprocessed/$method/LoveDA/img_dir/val"
  build "$method" \
    data/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Images \
    "data/preprocessed/$method/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Images"
done
