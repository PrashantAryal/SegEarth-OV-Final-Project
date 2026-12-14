"""Prepare a reproducible RAMP Cox's Bazar building-segmentation subset.

The downloaded RAMP dataset is left unchanged.  This script creates a new
prepared directory containing symlinks to selected GeoTIFFs and binary PNG
masks rasterized from the matched GeoJSON building footprints.

Example:
    python tools/dataset_converters/ramp_coxs_bazar.py \
      /data/dmlab/Prashant/SegEarth_data/RAMP-CoxsBazar \
      --out-dir /data/dmlab/Prashant/SegEarth_data/RAMP-CoxsBazar/prepared/n500_seed20261202 \
      --num-samples 500 --seed 20261202
"""
import argparse
import csv
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_geom


SOURCE_CRS = CRS.from_epsg(4326)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Rasterize RAMP Cox\'s Bazar GeoJSON labels to PNG masks.')
    parser.add_argument('dataset_root', type=Path,
                        help='Downloaded RAMP-CoxsBazar directory.')
    parser.add_argument('--out-dir', required=True, type=Path,
                        help='New prepared-data directory. It must not exist.')
    parser.add_argument('--num-samples', type=int, default=500,
                        help='Number of deterministic samples; use 0 for all.')
    parser.add_argument('--seed', type=int, default=20261202,
                        help='Random seed used to choose the subset.')
    return parser.parse_args()


def load_features(label_path):
    with label_path.open(encoding='utf-8') as handle:
        collection = json.load(handle)
    if collection.get('type') != 'FeatureCollection':
        raise ValueError(f'{label_path} is not a GeoJSON FeatureCollection.')
    return collection.get('features', [])


def rasterize_label(image_path, label_path):
    features = load_features(label_path)
    geometries = []
    with rasterio.open(image_path) as src:
        if src.count != 3:
            raise ValueError(f'{image_path} has {src.count} bands; expected RGB.')
        if src.crs is None:
            raise ValueError(f'{image_path} has no CRS.')
        for feature in features:
            geometry = feature.get('geometry')
            if geometry is None:
                continue
            if src.crs != SOURCE_CRS:
                geometry = transform_geom(SOURCE_CRS, src.crs, geometry)
            geometries.append((geometry, 1))
        mask = rasterize(
            geometries,
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            default_value=1,
            dtype='uint8',
            all_touched=False)
    if features and not mask.any():
        raise ValueError(
            f'{label_path} contains {len(features)} buildings but rasterizes to an empty mask.')
    return mask, len(features)


def main():
    args = parse_args()
    root = args.dataset_root.resolve()
    source_dir = root / 'source'
    label_dir = root / 'labels'
    if not source_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError('Expected source/ and labels/ below dataset_root.')
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(f'Output already exists: {args.out_dir}. Refusing to overwrite it.')

    images = {path.stem: path for path in source_dir.glob('*.tif')}
    labels = {path.stem: path for path in label_dir.glob('*.geojson')}
    if images.keys() != labels.keys():
        missing_labels = sorted(images.keys() - labels.keys())
        missing_images = sorted(labels.keys() - images.keys())
        raise ValueError(
            f'Image/label stems differ: {len(missing_labels)} missing labels, '
            f'{len(missing_images)} missing images.')

    stems = sorted(images)
    if args.num_samples < 0 or args.num_samples > len(stems):
        raise ValueError(f'--num-samples must be from 0 to {len(stems)}.')
    if args.num_samples:
        stems = sorted(random.Random(args.seed).sample(stems, args.num_samples))

    tmp_dir = args.out_dir.parent / f'.{args.out_dir.name}.incomplete'
    if tmp_dir.exists() or tmp_dir.is_symlink():
        raise FileExistsError(f'Temporary output already exists: {tmp_dir}. Inspect or remove it first.')
    image_out = tmp_dir / 'image'
    label_out = tmp_dir / 'label_cvt'
    image_out.mkdir(parents=True)
    label_out.mkdir()

    rows = []
    try:
        for index, stem in enumerate(stems, start=1):
            image_path = images[stem]
            mask, polygon_count = rasterize_label(image_path, labels[stem])
            os.symlink(image_path.resolve(), image_out / image_path.name)
            Image.fromarray(mask, mode='L').save(label_out / f'{stem}.png')
            rows.append((index, stem, polygon_count, int(mask.sum())))
            if index % 100 == 0 or index == len(stems):
                print(f'Prepared {index}/{len(stems)} tiles.', flush=True)

        with (tmp_dir / 'subset_manifest.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(('index', 'stem', 'geojson_building_count', 'building_pixel_count'))
            writer.writerows(rows)
        with (tmp_dir / 'preparation.json').open('w', encoding='utf-8') as handle:
            json.dump({
                'dataset': 'RAMP Coxs Bazar Bangladesh',
                'source_crs': 'EPSG:4326',
                'seed': args.seed,
                'requested_num_samples': args.num_samples,
                'prepared_num_samples': len(stems),
                'source_image_dir': str(source_dir),
                'source_label_dir': str(label_dir),
                'mask_values': {'background': 0, 'building': 1},
                'all_touched': False,
            }, handle, indent=2)
        tmp_dir.rename(args.out_dir)
    except Exception:
        # Preserve the incomplete directory for diagnosis rather than silently
        # deleting generated work.  It is never mistaken for a finished subset.
        raise

    print(f'Completed {len(stems)} tiles -> {args.out_dir}')


if __name__ == '__main__':
    main()
