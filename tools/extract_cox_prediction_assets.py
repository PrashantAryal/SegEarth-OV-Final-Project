#!/usr/bin/env python3
"""Split saved Cox's Bazar qualitative predictions into clean presentation assets.

The script performs no inference.  It uses the seven examples and prediction
masks already exported by ``export_cox_examples.py`` and writes, for each tile,
one raw RGB PNG and one RGB PNG with only the predicted building overlay.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--source-dir', type=Path,
        default=Path('results/cox_bazar/n500_selected_examples'))
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument(
        '--stems', default=None,
        help='Optional comma-separated tile UUIDs from the saved 500-tile prediction export. '
             'When omitted, extract the seven automatically selected examples.')
    return parser.parse_args()


def raw_rgb(path):
    with rasterio.open(path) as source:
        image = source.read([1, 2, 3])
    return np.moveaxis(image, 0, -1).astype(np.uint8)


def prediction_path(row, source_dir):
    recorded = Path(row['prediction_path'])
    if recorded.is_file():
        return recorded
    stable = source_dir / 'prediction_masks' / f'{row["stem"]}.png'
    if stable.is_file():
        return stable
    raise FileNotFoundError(f'Missing saved prediction for {row["stem"]}: {stable}')


def overlay_prediction(raw, prediction):
    if prediction.shape != raw.shape[:2]:
        prediction = np.asarray(
            Image.fromarray(prediction).resize(
                (raw.shape[1], raw.shape[0]), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    overlay = raw.astype(np.float32)
    building = prediction == 1
    overlay[building] = 0.45 * overlay[building] + 0.55 * np.asarray([230, 30, 30])
    return overlay.astype(np.uint8)


def main():
    args = parse_args()
    source_dir = args.source_dir.resolve()
    selection_path = source_dir / 'selection.json'
    if not selection_path.is_file():
        raise FileNotFoundError(f'Missing selection metadata: {selection_path}')
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(f'Output already exists: {args.out_dir}')

    if args.stems:
        stems = [stem.strip() for stem in args.stems.split(',') if stem.strip()]
        if not 1 <= len(stems) <= 8 or len(stems) != len(set(stems)):
            raise ValueError('Provide one to eight distinct comma-separated tile UUIDs.')
        metrics_path = source_dir / 'per_image_metrics.csv'
        if not metrics_path.is_file():
            raise FileNotFoundError(f'Missing per-image metrics: {metrics_path}')
        with metrics_path.open(newline='', encoding='utf-8') as handle:
            metrics_by_stem = {row['stem']: row for row in csv.DictReader(handle)}
        missing = [stem for stem in stems if stem not in metrics_by_stem]
        if missing:
            raise ValueError(f'Tile UUIDs are not present in the saved prediction export: {missing}')
        selected = [metrics_by_stem[stem] for stem in stems]
        selection_kind = 'contact_sheet_choice'
    else:
        selected = json.loads(selection_path.read_text(encoding='utf-8'))
        if len(selected) != 7:
            raise ValueError(f'Expected seven selected examples; found {len(selected)}.')
        selection_kind = 'automatic_selection'

    temporary_dir = args.out_dir.parent / f'.{args.out_dir.name}.incomplete'
    if temporary_dir.exists() or temporary_dir.is_symlink():
        raise FileExistsError(f'Incomplete output already exists: {temporary_dir}')
    raw_dir = temporary_dir / 'raw_rgb'
    overlay_dir = temporary_dir / 'prediction_overlay'
    raw_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)

    manifest = []
    for index, row in enumerate(selected, start=1):
        raw = raw_rgb(row['image_path'])
        prediction = np.asarray(Image.open(prediction_path(row, source_dir)), dtype=np.uint8)
        overlay = overlay_prediction(raw, prediction)
        prefix = f'{index:02d}_{row["stem"]}'
        raw_name = f'{prefix}_raw.png'
        overlay_name = f'{prefix}_prediction.png'
        Image.fromarray(raw).save(raw_dir / raw_name)
        Image.fromarray(overlay).save(overlay_dir / overlay_name)
        manifest.append({
            'index': index,
            'stem': row['stem'],
            'selection_kind': row.get('kind', selection_kind),
            'building_iou': f'{float(row["building_iou"]):.3f}',
            'raw_file': f'raw_rgb/{raw_name}',
            'prediction_overlay_file': f'prediction_overlay/{overlay_name}',
        })
        print(f'Exported {prefix}', flush=True)

    with (temporary_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    temporary_dir.rename(args.out_dir)
    print(f'Exported {len(manifest)} Cox raw/prediction asset pairs -> {args.out_dir}')


if __name__ == '__main__':
    main()
