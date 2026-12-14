#!/usr/bin/env bash
# Build the six derived image-only validation trees used by the preprocessing
# ablation. Labels remain in their original directories and are never edited.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

build() {
  local method="$1"
  local source="$2"
  local output="$3"
  python tools/preprocess_images.py \
    --method "$method" \
    --input "$source" \
    --output "$output"
}

for method in percentile clahe gamma08; do
  build "$method" \
    data/OpenEarthMap/img_dir/val \
    "data/preprocessed/$method/OpenEarthMap/img_dir/val"
  build "$method" \
    data/WHU-BD/val/image \
    "data/preprocessed/$method/WHU-BD/val/image"
done
