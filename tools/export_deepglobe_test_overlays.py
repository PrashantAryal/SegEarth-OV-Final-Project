#!/usr/bin/env python3
"""Export clean SegEarth-OV prediction assets for unlabelled DeepGlobe images.

The public DeepGlobe ``test`` split does not provide semantic masks.  This
tool intentionally performs prediction-only inference: it neither computes
nor displays IoU. It writes separate raw-RGB and filled translucent semantic
prediction images, suitable for a conventional qualitative-result figure.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import custom_datasets  # noqa: F401 - registers local datasets
import segearth_segmentor  # noqa: F401 - registers the model
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmseg.apis import inference_model
from mmseg.registry import MODELS


CLASS_NAMES = (
    'unknown/background', 'urban land', 'agriculture land', 'rangeland',
    'forest land', 'water', 'barren land',
)
PALETTE = np.asarray(
    [[0, 0, 0], [0, 255, 255], [255, 255, 0], [255, 0, 255],
     [0, 255, 0], [0, 0, 255], [255, 255, 255]],
    dtype=np.uint8,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/cfg_deepglobe_landcover_train803.py')
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--images', nargs='+', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--style', choices=('boundaries', 'transparent'), default='transparent',
        help='Use a filled low-alpha region overlay (default) or coloured class boundaries.')
    parser.add_argument('--alpha', type=float, default=0.48)
    return parser.parse_args()


def resize_labels(labels, shape):
    if labels.shape == shape:
        return labels
    return np.asarray(
        Image.fromarray(labels).resize((shape[1], shape[0]), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )


def class_boundaries(labels):
    """Return pixels adjacent to a prediction with a different class."""
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return boundary


def render(raw, prediction, style, alpha):
    coloured = PALETTE[prediction].astype(np.float32)
    rendered = raw.astype(np.float32).copy()
    if style == 'transparent':
        foreground = prediction != 0
        rendered[foreground] = (
            (1.0 - alpha) * rendered[foreground] + alpha * coloured[foreground]
        )
    else:
        # Boundaries expose the semantic structure without obscuring terrain.
        boundary = class_boundaries(prediction)
        rendered[boundary] = (
            0.20 * rendered[boundary] + 0.80 * coloured[boundary]
        )
    return rendered.astype(np.uint8)


def write_assets(raw_path, prediction_path, image_path, prediction, style, alpha):
    raw = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.uint8)
    prediction = resize_labels(prediction, raw.shape[:2])
    overlay = render(raw, prediction, style, alpha)
    Image.fromarray(raw).save(raw_path)
    Image.fromarray(overlay).save(prediction_path)


def main():
    args = parse_args()
    if not 0.0 < args.alpha <= 1.0:
        raise ValueError('--alpha must be in (0, 1].')
    if args.work_dir.exists() or args.work_dir.is_symlink():
        raise FileExistsError(f'{args.work_dir} already exists; refusing to overwrite it.')
    missing = [str(path) for path in args.images if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing input image(s): ' + ', '.join(missing))

    raw_dir = args.work_dir / 'raw_rgb'
    prediction_dir = args.work_dir / 'prediction_overlay'
    raw_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)
    config = Config.fromfile(args.config)
    # This config normally evaluates labelled train images.  Remove annotation
    # loading so unlabelled test images can pass through the same model safely.
    config.test_pipeline = [
        step for step in config.test_pipeline if step.get('type') != 'LoadAnnotations'
    ]
    # ``mmseg.apis.init_model`` inserts ``pretrained=None`` when there is no
    # checkpoint.  SegEarth's lightweight constructor deliberately has no
    # ``pretrained`` parameter because it loads the selected CLIP weights
    # internally.  Build it directly, as the repository's Runner does.
    init_default_scope(config.get('default_scope', 'mmseg'))
    model = MODELS.build(config.model)
    model.cfg = config
    model.to(args.device)
    model.eval()

    manifest = []
    for index, image_path in enumerate(args.images, start=1):
        result = inference_model(model, str(image_path))
        prediction = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
        invalid = set(np.unique(prediction)) - set(range(len(CLASS_NAMES)))
        if invalid:
            raise ValueError(f'Unexpected labels for {image_path.name}: {sorted(invalid)}')
        prefix = f'{index:02d}_{image_path.stem}'
        raw_filename = f'{prefix}_raw.png'
        prediction_filename = f'{prefix}_prediction.png'
        write_assets(
            raw_dir / raw_filename,
            prediction_dir / prediction_filename,
            image_path,
            prediction,
            args.style,
            args.alpha,
        )
        manifest.append({
            'raw_rgb': f'raw_rgb/{raw_filename}',
            'prediction_overlay': f'prediction_overlay/{prediction_filename}',
            'source_image': str(image_path),
            'render_style': args.style,
            'classes': [CLASS_NAMES[i] for i in sorted(np.unique(prediction))],
        })
        print(f'Exported {prediction_filename}', flush=True)

    (args.work_dir / 'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Completed {len(manifest)} unlabelled DeepGlobe prediction overlays -> {args.work_dir}')


if __name__ == '__main__':
    main()
