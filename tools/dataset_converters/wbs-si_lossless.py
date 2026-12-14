"""Create lossless binary WBS-SI masks for SegEarth-OV evaluation.

The source masks are JPEG files.  Saving 0/1 masks again as JPEG introduces
compression values such as 2, which are not valid IDs for binary evaluation.
This converter thresholds the source masks and writes lossless PNG labels.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert WBS-SI masks to lossless binary PNG labels.')
    parser.add_argument('dataset_path', help='Directory containing Masks/.')
    parser.add_argument('--out-dir', required=True,
                        help='Output directory for PNG binary masks.')
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.dataset_path) / 'Masks'
    destination = Path(args.out_dir)

    if not source.is_dir():
        raise FileNotFoundError(f'Missing source mask directory: {source}')
    if destination.exists():
        raise FileExistsError(
            f'Output directory already exists; refusing to overwrite: '
            f'{destination}')

    masks = sorted(source.glob('*.jpg'))
    if not masks:
        raise RuntimeError(f'No .jpg masks found in {source}')

    destination.mkdir(parents=True)
    for index, mask_path in enumerate(masks, start=1):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f'Could not read mask: {mask_path}')
        binary = (mask >= 128).astype(np.uint8)
        output_path = destination / f'{mask_path.stem}.png'
        if not cv2.imwrite(str(output_path), binary):
            raise RuntimeError(f'Could not write mask: {output_path}')
        if index % 500 == 0 or index == len(masks):
            print(f'Converted {index}/{len(masks)} masks.')

    print(f'Completed {len(masks)} lossless masks -> {destination}')


if __name__ == '__main__':
    main()
