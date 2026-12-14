#!/usr/bin/env python3
"""Render clean two-panel Cox's Bazar figures from an existing prediction export.

This performs no inference.  It reads the seven examples selected by
``export_cox_examples.py`` and recreates them with raw RGB on the left,
the red building prediction on the right, and only Building IoU as text.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--source-dir', type=Path,
        default=Path('results/cox_bazar/n500_selected_examples'),
        help='Existing Cox prediction export containing selection.json.')
    parser.add_argument(
        '--stems', default=None,
        help='Optional comma-separated tile stems chosen from the contact sheets. '
             'When omitted, render the original seven automatically selected examples.')
    parser.add_argument('--out-dir', required=True, type=Path)
    return parser.parse_args()


def raw_rgb(path):
    with rasterio.open(path) as source:
        image = source.read([1, 2, 3])
    return np.moveaxis(image, 0, -1).astype(np.uint8)


def render(output_path, row, source_dir):
    raw = raw_rgb(row['image_path'])
    prediction_path = Path(row['prediction_path'])
    # The original export records a path inside its temporary directory.  That
    # directory is atomically renamed on success, so resolve the stable final
    # location when reading an already-completed export.
    if not prediction_path.is_file():
        prediction_path = source_dir / 'prediction_masks' / f'{row["stem"]}.png'
    if not prediction_path.is_file():
        raise FileNotFoundError(f'Missing prediction mask for {row["stem"]}: {prediction_path}')
    prediction = np.asarray(Image.open(prediction_path), dtype=np.uint8)
    if prediction.shape != raw.shape[:2]:
        prediction = np.asarray(
            Image.fromarray(prediction).resize(
                (raw.shape[1], raw.shape[0]), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    overlay = raw.astype(np.float32)
    building = prediction == 1
    overlay[building] = 0.45 * overlay[building] + 0.55 * np.asarray([230, 30, 30])
    overlay = overlay.astype(np.uint8)

    height, width = raw.shape[:2]
    title_height = 34
    canvas = Image.new('RGB', (2 * width, title_height + height), 'white')
    canvas.paste(Image.fromarray(raw), (0, title_height))
    canvas.paste(Image.fromarray(overlay), (width, title_height))
    draw = ImageDraw.Draw(canvas)
    title = f'Building IoU: {float(row["building_iou"]):.3f}'
    title_box = draw.textbbox((0, 0), title)
    draw.text(((2 * width - (title_box[2] - title_box[0])) // 2, 9), title, fill='black')
    canvas.save(output_path)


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
            raise ValueError('Provide one to eight distinct comma-separated tile stems.')
        metrics_path = source_dir / 'per_image_metrics.csv'
        if not metrics_path.is_file():
            raise FileNotFoundError(f'Missing per-image metrics: {metrics_path}')
        with metrics_path.open(newline='', encoding='utf-8') as handle:
            metrics_by_stem = {row['stem']: row for row in csv.DictReader(handle)}
        missing = [stem for stem in stems if stem not in metrics_by_stem]
        if missing:
            raise ValueError(f'Tile stems not present in the prediction export: {missing}')
        selected = [metrics_by_stem[stem] for stem in stems]
        selection_group = 'contact_sheet_choice'
    else:
        selected = json.loads(selection_path.read_text(encoding='utf-8'))
        if len(selected) != 7:
            raise ValueError(f'Expected seven selected RAMP examples; found {len(selected)}.')
        selection_group = 'automatic_selection'

    temporary_dir = args.out_dir.parent / f'.{args.out_dir.name}.incomplete'
    if temporary_dir.exists() or temporary_dir.is_symlink():
        raise FileExistsError(f'Incomplete output already exists: {temporary_dir}')
    temporary_dir.mkdir(parents=True)
    manifest = []
    for index, row in enumerate(selected, start=1):
        filename = f'{index:02d}_{row["stem"]}.png'
        render(temporary_dir / filename, row, source_dir)
        manifest.append({
            'file': filename,
            'stem': row['stem'],
            'building_iou': row['building_iou'],
            'selection_group': selection_group,
        })
    (temporary_dir / 'selection.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    temporary_dir.rename(args.out_dir)
    print(f'Rendered {len(selected)} clean Cox\'s Bazar examples -> {args.out_dir}')


if __name__ == '__main__':
    main()
