#!/usr/bin/env python3
"""Export clean DeepGlobe qualitative examples from a SegEarth-OV run.

The public DeepGlobe Land Cover validation/test labels are unavailable, so this
uses the already declared 803-image labelled training partition strictly as a
zero-shot qualitative study.  It reruns standard inference once, chooses up to
six representative high-IoU tiles (one per foreground class) and two difficult
tiles, then saves figures with raw RGB imagery and a transparent semantic
prediction overlay, with only the per-tile mIoU as text.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import custom_datasets  # noqa: F401 - registers local datasets
import segearth_segmentor  # noqa: F401 - registers the model
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner


CLASS_NAMES = (
    'unknown_background', 'urban_land', 'agriculture_land', 'rangeland',
    'forest_land', 'water', 'barren_land',
)
PALETTE = np.asarray(
    [[0, 0, 0], [0, 255, 255], [255, 255, 0], [255, 0, 255],
     [0, 255, 0], [0, 0, 255], [255, 255, 255]],
    dtype=np.uint8,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cfg_deepglobe_landcover_train803.py')
    parser.add_argument('--work-dir', required=True, type=Path)
    return parser.parse_args()


def resize_labels(labels, shape):
    if labels.shape == shape:
        return labels
    return np.asarray(
        Image.fromarray(labels).resize((shape[1], shape[0]), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )


def tile_miou(prediction, ground_truth):
    """Mean IoU over classes present in prediction or ground truth on one tile."""
    ious = []
    for class_id in range(len(CLASS_NAMES)):
        predicted = prediction == class_id
        labelled = ground_truth == class_id
        union = int(np.logical_or(predicted, labelled).sum())
        if union:
            ious.append(float(np.logical_and(predicted, labelled).sum()) / union)
    return float(np.mean(ious)) if ious else 1.0


def record_for_sample(data_sample):
    metadata = data_sample.metainfo
    image_path = Path(metadata['img_path']).resolve()
    prediction = data_sample.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    ground_truth = data_sample.gt_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    prediction = resize_labels(prediction, ground_truth.shape)
    if not set(np.unique(prediction)).issubset(range(len(CLASS_NAMES))):
        raise ValueError(f'Unexpected prediction labels for {image_path.name}: {np.unique(prediction)}')
    supports = np.bincount(ground_truth.ravel(), minlength=len(CLASS_NAMES))
    return {
        'stem': image_path.stem,
        'image_path': str(image_path),
        'tile_miou': tile_miou(prediction, ground_truth),
        'gt_support': supports.tolist(),
        'prediction': prediction,
    }


def write_figure(output_path, row):
    raw = np.asarray(Image.open(row['image_path']).convert('RGB'), dtype=np.uint8)
    prediction = resize_labels(row['prediction'], raw.shape[:2])
    # Keep unknown/background pixels as the original imagery.  Foreground
    # labels are transparent overlays, not an opaque full-image mask.
    overlay = raw.astype(np.float32)
    foreground = prediction != 0
    coloured_prediction = PALETTE[prediction].astype(np.float32)
    overlay[foreground] = (
        0.55 * raw[foreground].astype(np.float32)
        + 0.45 * coloured_prediction[foreground]
    )
    overlay = overlay.astype(np.uint8)

    height, width = raw.shape[:2]
    title_height = 34
    canvas = Image.new('RGB', (2 * width, title_height + height), 'white')
    canvas.paste(Image.fromarray(raw), (0, title_height))
    canvas.paste(Image.fromarray(overlay), (width, title_height))
    draw = ImageDraw.Draw(canvas)
    title = f'Tile mIoU: {row["tile_miou"]:.3f}'
    title_box = draw.textbbox((0, 0), title)
    draw.text(((2 * width - (title_box[2] - title_box[0])) // 2, 9), title, fill='black')
    canvas.save(output_path)


class ExampleSelectionHook(Hook):
    priority = 'LOWEST'

    def __init__(self, temporary_dir):
        self.temporary_dir = temporary_dir
        self.best_by_class = {}
        self.worst = []
        self.sample_count = 0

    def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for data_sample in outputs:
            row = record_for_sample(data_sample)
            self.sample_count += 1
            for class_id in range(1, len(CLASS_NAMES)):
                if row['gt_support'][class_id] and (
                    class_id not in self.best_by_class
                    or row['tile_miou'] > self.best_by_class[class_id]['tile_miou']
                ):
                    self.best_by_class[class_id] = row

            self.worst.append(row)
            self.worst.sort(key=lambda item: (item['tile_miou'], -sum(item['gt_support'])))
            del self.worst[10:]

    def after_test(self, runner, metrics=None):
        if self.sample_count != 803:
            raise ValueError(f'Expected 803 DeepGlobe samples; received {self.sample_count}.')

        selected, used_stems = [], set()
        for class_id in range(1, len(CLASS_NAMES)):
            row = self.best_by_class.get(class_id)
            if row is not None and row['stem'] not in used_stems:
                selected.append((CLASS_NAMES[class_id], row))
                used_stems.add(row['stem'])
        for row in self.worst:
            if row['stem'] not in used_stems:
                selected.append(('difficult', row))
                used_stems.add(row['stem'])
            if len(selected) >= 8:
                break
        if not 5 <= len(selected) <= 8:
            raise ValueError(f'Expected 5--8 distinct examples; selected {len(selected)}.')

        figure_dir = self.temporary_dir / 'selected_examples'
        figure_dir.mkdir(parents=True)
        manifest = []
        for index, (selection_group, row) in enumerate(selected, start=1):
            filename = f'{index:02d}_{selection_group}_{row["stem"]}.png'
            write_figure(figure_dir / filename, row)
            manifest.append({
                'file': filename,
                'selection_group': selection_group,
                'stem': row['stem'],
                'tile_miou': row['tile_miou'],
            })
        (self.temporary_dir / 'selection.json').write_text(
            json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(f'Exported {len(selected)} DeepGlobe qualitative figures.', flush=True)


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
    runner.register_hook(ExampleSelectionHook(temporary_dir), priority='LOWEST')
    results = runner.test()
    (temporary_dir / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    temporary_dir.rename(args.work_dir)
    print(f'Completed DeepGlobe qualitative export -> {args.work_dir}')


if __name__ == '__main__':
    main()
