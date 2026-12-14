"""Prepare the labelled DeepGlobe Land Cover training split for SegEarth-OV.

The public DeepGlobe archive contains 803 labelled ``train`` images; its
validation and test images have no public masks.  This converter only reads
``train`` and creates image symlinks plus single-channel class-ID PNG labels
in a new output directory.

Example:
    python tools/dataset_converters/deepglobe_landcover.py \
        /data/dmlab/Prashant/SegEarth_data/DeepGlobe-LandCover/extracted/train \
        --out-dir /data/dmlab/Prashant/SegEarth_data/DeepGlobe-LandCover/prepared/labeled_train803
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


# Official DeepGlobe Land Cover RGB encodings.  ID zero is kept as the
# challenge's unknown/background class, rather than silently discarded.
PALETTE = {
    (0, 0, 0): ('unknown/background', 0),
    (0, 255, 255): ('urban land', 1),
    (255, 255, 0): ('agriculture land', 2),
    (255, 0, 255): ('rangeland', 3),
    (0, 255, 0): ('forest land', 4),
    (0, 0, 255): ('water', 5),
    (255, 255, 255): ('barren land', 6),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert labelled DeepGlobe RGB masks to class-ID PNGs.')
    parser.add_argument('train_dir', type=Path,
                        help='Directory containing *_sat.jpg and *_mask.png.')
    parser.add_argument('--out-dir', required=True, type=Path,
                        help='New output directory; it must not already exist.')
    return parser.parse_args()


def convert_mask(mask_path):
    rgb = np.asarray(Image.open(mask_path).convert('RGB'), dtype=np.uint8)
    label = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    class_counts = {}
    for color, (name, class_id) in PALETTE.items():
        matches = np.all(rgb == color, axis=-1)
        label[matches] = class_id
        class_counts[name] = int(matches.sum())
    if np.any(label == 255):
        unexpected = np.unique(rgb[label == 255].reshape(-1, 3), axis=0)
        preview = unexpected[:10].tolist()
        raise ValueError(
            f'{mask_path} contains {len(unexpected)} unexpected RGB colours; '
            f'first values: {preview}')
    return label, class_counts


def main():
    args = parse_args()
    train_dir = args.train_dir.resolve()
    if not train_dir.is_dir():
        raise FileNotFoundError(f'Not a directory: {train_dir}')
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(f'Output already exists: {args.out_dir}. Refusing to overwrite it.')

    images = {path.name.removesuffix('_sat.jpg'): path
              for path in train_dir.glob('*_sat.jpg')}
    masks = {path.name.removesuffix('_mask.png'): path
             for path in train_dir.glob('*_mask.png')}
    if images.keys() != masks.keys():
        raise ValueError(
            f'Image/mask stems differ: {len(images.keys() - masks.keys())} missing masks, '
            f'{len(masks.keys() - images.keys())} missing images.')
    if len(images) != 803:
        raise ValueError(f'Expected exactly 803 labelled training pairs; found {len(images)}.')

    tmp_dir = args.out_dir.parent / f'.{args.out_dir.name}.incomplete'
    if tmp_dir.exists() or tmp_dir.is_symlink():
        raise FileExistsError(f'Temporary output already exists: {tmp_dir}. Inspect it first.')
    image_out = tmp_dir / 'image'
    label_out = tmp_dir / 'label_cvt'
    image_out.mkdir(parents=True)
    label_out.mkdir()

    names = [name for name, _ in PALETTE.values()]
    rows = []
    totals = {name: 0 for name in names}
    try:
        for index, stem in enumerate(sorted(images), start=1):
            image_path, mask_path = images[stem], masks[stem]
            label, counts = convert_mask(mask_path)
            image_name = image_path.name
            label_name = image_name.removesuffix('.jpg') + '.png'
            os.symlink(image_path.resolve(), image_out / image_name)
            Image.fromarray(label, mode='L').save(label_out / label_name)
            for name in names:
                totals[name] += counts[name]
            rows.append({
                'index': index,
                'stem': stem,
                'image': image_name,
                **{f'{name}_pixels': counts[name] for name in names},
            })
            if index % 100 == 0 or index == len(images):
                print(f'Prepared {index}/{len(images)} tiles.', flush=True)

        with (tmp_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with (tmp_dir / 'preparation.json').open('w', encoding='utf-8') as handle:
            json.dump({
                'dataset': 'DeepGlobe Land Cover Classification',
                'source_split': 'train',
                'source_train_dir': str(train_dir),
                'pair_count': len(images),
                'mask_encoding': {name: {'id': class_id, 'rgb': list(color)}
                                  for color, (name, class_id) in PALETTE.items()},
                'pixel_totals': totals,
            }, handle, indent=2)
        tmp_dir.rename(args.out_dir)
    except Exception:
        # Preserve an incomplete directory for diagnosis; never mistake it for
        # a finished prepared dataset.
        raise
    print(f'Completed {len(images)} labelled tiles -> {args.out_dir}')


if __name__ == '__main__':
    main()
