"""Export objective Cox's Bazar qualitative examples from a SegEarth run.

The script performs one standard MMSeg test pass and saves each prediction
mask.  It then selects five high-IoU building examples across increasing
ground-truth building coverage, plus a false-negative and a false-positive
case.  Each final PNG has raw RGB imagery on the left and the SegEarth-OV
building prediction overlaid in red on the right.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio

# ``python tools/export_cox_examples.py`` puts ``tools/`` rather than the
# repository root on sys.path.  Add the root explicitly so this utility can
# import SegEarth-OV's local model and dataset registrations from any cwd.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import segearth_segmentor  # noqa: F401 - registers the model
import custom_datasets  # noqa: F401 - registers the dataset
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cfg_ramp_coxs_bazar_n500.py')
    parser.add_argument('--work-dir', required=True, type=Path)
    return parser.parse_args()


def binary_iou(prediction, ground_truth):
    intersection = int(np.logical_and(prediction == 1, ground_truth == 1).sum())
    union = int(np.logical_or(prediction == 1, ground_truth == 1).sum())
    return (intersection / union if union else 1.0), intersection, union


def raw_rgb(path):
    with rasterio.open(path) as source:
        image = source.read([1, 2, 3])
    return np.moveaxis(image, 0, -1).astype(np.uint8)


def write_pair(output_path, row, prediction_path):
    raw = raw_rgb(row['image_path'])
    prediction = np.asarray(Image.open(prediction_path), dtype=np.uint8)
    if raw.shape[:2] != prediction.shape:
        raise ValueError(f"Shape mismatch for {row['stem']}: {raw.shape[:2]} vs {prediction.shape}")

    overlay = raw.astype(np.float32)
    building = prediction == 1
    overlay[building] = 0.45 * overlay[building] + 0.55 * np.array([230, 30, 30])
    overlay = overlay.astype(np.uint8)

    height, width = raw.shape[:2]
    header = 46
    footer = 32
    canvas = Image.new('RGB', (2 * width, header + height + footer), 'white')
    canvas.paste(Image.fromarray(raw), (0, header))
    canvas.paste(Image.fromarray(overlay), (width, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 7), f"{row['kind']} | tile {row['stem']}", fill='black')
    draw.text((6, 25), 'Raw RGB image', fill='black')
    draw.text((width + 6, 25), 'SegEarth-OV prediction (red = building)', fill='black')
    draw.text(
        (6, header + height + 8),
        f"Building IoU: {float(row['building_iou']):.3f} | "
        f"GT pixels: {row['gt_pixels']} | predicted pixels: {row['pred_pixels']}",
        fill='black')
    canvas.save(output_path)


class PredictionExportHook(Hook):
    priority = 'LOWEST'

    def __init__(self, temporary_dir):
        self.temporary_dir = temporary_dir
        self.prediction_dir = temporary_dir / 'prediction_masks'
        self.rows = []

    def before_test(self, runner):
        self.prediction_dir.mkdir(parents=True)

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for data_sample in outputs:
            metadata = data_sample.metainfo
            image_path = Path(metadata['img_path']).resolve()
            stem = image_path.stem
            prediction = data_sample.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
            ground_truth = data_sample.gt_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
            if prediction.shape != ground_truth.shape:
                prediction = np.asarray(
                    Image.fromarray(prediction).resize(
                        (ground_truth.shape[1], ground_truth.shape[0]), Image.Resampling.NEAREST),
                    dtype=np.uint8)
            if not set(np.unique(prediction)).issubset({0, 1}):
                raise ValueError(f'Unexpected prediction labels for {stem}: {np.unique(prediction)}')
            iou, intersection, union = binary_iou(prediction, ground_truth)
            prediction_path = self.prediction_dir / f'{stem}.png'
            Image.fromarray(prediction, mode='L').save(prediction_path)
            self.rows.append({
                'stem': stem,
                'image_path': str(image_path),
                'prediction_path': str(prediction_path),
                'building_iou': iou,
                'intersection': intersection,
                'union': union,
                'gt_pixels': int((ground_truth == 1).sum()),
                'pred_pixels': int((prediction == 1).sum()),
            })

    def after_test(self, runner, metrics=None):
        if len(self.rows) != 500:
            raise ValueError(f'Expected 500 test samples; received {len(self.rows)}.')
        positive = sorted((row for row in self.rows if row['gt_pixels'] > 0), key=lambda row: row['gt_pixels'])
        empty = [row for row in self.rows if row['gt_pixels'] == 0]
        if len(positive) != 407 or len(empty) != 93:
            raise ValueError(f'Unexpected split: {len(positive)} positive and {len(empty)} empty tiles.')

        # Five coverage strata create varied but objectively well-segmented scenes.
        selected = []
        names = ('success_sparse', 'success_low', 'success_medium', 'success_high', 'success_dense')
        for name, group in zip(names, np.array_split(np.array(positive, dtype=object), 5)):
            row = max(group.tolist(), key=lambda item: (item['building_iou'], item['intersection']))
            row = dict(row)
            row['kind'] = name
            selected.append(row)

        false_negative = dict(min(positive, key=lambda row: (row['building_iou'], -row['gt_pixels'])))
        false_negative['kind'] = 'failure_false_negative'
        false_positive = dict(max(empty, key=lambda row: row['pred_pixels']))
        false_positive['kind'] = 'failure_false_positive'
        selected.extend((false_negative, false_positive))

        with (self.temporary_dir / 'per_image_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

        figures_dir = self.temporary_dir / 'selected_examples'
        figures_dir.mkdir()
        for index, row in enumerate(selected, start=1):
            prediction_path = Path(row['prediction_path'])
            write_pair(figures_dir / f'{index:02d}_{row["kind"]}_{row["stem"]}.png', row, prediction_path)

        with (self.temporary_dir / 'selection.json').open('w', encoding='utf-8') as handle:
            json.dump(selected, handle, indent=2)
        print(f'Exported {len(self.rows)} masks and {len(selected)} selected examples.', flush=True)


def main():
    args = parse_args()
    if args.work_dir.exists() or args.work_dir.is_symlink():
        raise FileExistsError(f'{args.work_dir} already exists; refusing to overwrite it.')
    temporary_dir = args.work_dir.parent / f'.{args.work_dir.name}.incomplete'
    if temporary_dir.exists() or temporary_dir.is_symlink():
        raise FileExistsError(f'{temporary_dir} already exists; inspect it before retrying.')
    temporary_dir.mkdir(parents=True)

    config = Config.fromfile(args.config)
    config.work_dir = str(temporary_dir)
    runner = Runner.from_cfg(config)
    runner.register_hook(PredictionExportHook(temporary_dir), priority='LOWEST')
    results = runner.test()

    with (temporary_dir / 'results.json').open('w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2)
    temporary_dir.rename(args.work_dir)
    print(f'Completed prediction export -> {args.work_dir}')


if __name__ == '__main__':
    main()
