#!/usr/bin/env python3
"""Create a label-free, preprocessed copy of a validation image directory.

The source directory is never modified.  Images are written first to a sibling
``.incomplete`` directory and renamed only after every image succeeds, making
interrupted runs easy to detect and safe to restart after inspection.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}


def percentile_stretch(image: np.ndarray) -> np.ndarray:
    """Independently stretch each color channel from its 2nd to 98th percentile."""
    channels = image.shape[2] if image.ndim == 3 else 1
    work = image[..., :3] if channels >= 3 else image
    axes = (0, 1)
    low = np.percentile(work, 2, axis=axes, keepdims=True)
    high = np.percentile(work, 98, axis=axes, keepdims=True)
    scale = np.maximum(high - low, 1.0)
    stretched = np.clip((work.astype(np.float32) - low) * 255.0 / scale, 0, 255)
    stretched = np.rint(stretched).astype(np.uint8)
    if channels == 4:
        return np.concatenate((stretched, image[..., 3:4]), axis=2)
    return stretched


def clahe_luminance(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE (clip limit 2.0, 8x8 tiles) to CIELAB luminance only."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if image.ndim == 2:
        return clahe.apply(image)

    color = image[..., :3]
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if image.shape[2] == 4:
        return np.concatenate((processed, image[..., 3:4]), axis=2)
    return processed


def gamma_08(image: np.ndarray) -> np.ndarray:
    """Apply the fixed brightening transform y=255*(x/255)^0.8."""
    channels = image.shape[2] if image.ndim == 3 else 1
    work = image[..., :3] if channels >= 3 else image
    processed = np.rint(255.0 * np.power(work.astype(np.float32) / 255.0, 0.8))
    processed = processed.astype(np.uint8)
    if channels == 4:
        return np.concatenate((processed, image[..., 3:4]), axis=2)
    return processed


METHODS = {
    'percentile': percentile_stretch,
    'clahe': clahe_luminance,
    'gamma08': gamma_08,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--input', type=Path, required=True, dest='input_dir')
    parser.add_argument('--output', type=Path, required=True, dest='output_dir')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.input_dir.resolve()
    output = args.output_dir.resolve()

    if not source.is_dir():
        raise SystemExit(f'Input directory does not exist: {source}')
    if output.exists():
        raise SystemExit(f'Output already exists; refusing to overwrite: {output}')

    incomplete = output.with_name(f'{output.name}.incomplete')
    if incomplete.exists():
        raise SystemExit(
            f'Incomplete output exists; inspect it before removing it: {incomplete}')

    images = sorted(
        path for path in source.rglob('*')
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f'No supported images found in: {source}')

    transform = METHODS[args.method]
    incomplete.mkdir(parents=True)
    for index, image_path in enumerate(images, start=1):
        relative_path = image_path.relative_to(source)
        destination = incomplete / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f'Could not read image: {image_path}')
        if image.dtype != np.uint8:
            raise RuntimeError(
                f'Expected uint8 image, got {image.dtype} for {image_path}')
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise RuntimeError(f'Unsupported image shape {image.shape} for {image_path}')
        if not cv2.imwrite(str(destination), transform(image)):
            raise RuntimeError(f'Could not write image: {destination}')
        if index % 100 == 0 or index == len(images):
            print(f'{args.method}: {index}/{len(images)} images', flush=True)

    manifest = {
        'method': args.method,
        'parameters': {
            'percentile': 'per-channel 2nd--98th percentile stretch',
            'clahe': 'CIELAB luminance, clipLimit=2.0, tileGridSize=(8,8)',
            'gamma08': 'y=255*(x/255)^0.8',
        }[args.method],
        'source': str(source),
        'image_count': len(images),
    }
    (incomplete / 'preprocess_manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    incomplete.rename(output)
    print(f'Completed {args.method}: {len(images)} images -> {output}')


if __name__ == '__main__':
    main()
