#!/usr/bin/env bash
# Build CHN6-CUG derived image-only inputs; original images and labels remain
# unchanged. This script is intentionally separate from the completed OEM/WHU
# build so that it never encounters or overwrites those outputs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

for method in percentile clahe gamma08; do
  python tools/preprocess_images.py \
    --method "$method" \
    --input data/CHN6-CUG/val/image_cvt \
    --output "data/preprocessed/$method/CHN6-CUG/val/image_cvt"
done
