"""Create labelled contact sheets from Cox's Bazar MMSeg visualizations.

Candidate scenes are selected reproducibly from the subset manifest by ground
truth building coverage.  The resulting sheets help a human select genuine
success and failure examples; they do not rank examples by prediction quality.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--visualization-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--per-sheet', type=int, default=25)
    return parser.parse_args()


def visualization_path(directory, stem):
    return directory / f'test_{stem}.tif_0.png'


def evenly_spaced(items, count):
    if len(items) <= count:
        return items
    indexes = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[i] for i in indexes]


def draw_sheet(rows, title, visual_dir, output_path, columns=5, thumb_width=360):
    source_images = []
    for row in rows:
        path = visualization_path(visual_dir, row['stem'])
        if not path.is_file():
            raise FileNotFoundError(f'Missing visualization: {path}')
        source_images.append(Image.open(path).convert('RGB'))

    ratio = source_images[0].height / source_images[0].width
    thumb_height = round(thumb_width * ratio)
    header_height = 30
    title_height = 42
    rows_count = (len(source_images) + columns - 1) // columns
    sheet = Image.new(
        'RGB',
        (columns * thumb_width, title_height + rows_count * (thumb_height + header_height)),
        'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 12), title, fill='black')

    for index, (source, row) in enumerate(zip(source_images, rows)):
        column = index % columns
        row_index = index // columns
        x = column * thumb_width
        y = title_height + row_index * (thumb_height + header_height)
        sheet.paste(source.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS), (x, y))
        caption = f"{row['stem'][:8]}  |  building pixels: {row['building_pixel_count']}"
        draw.text((x + 4, y + thumb_height + 7), caption, fill='black')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)
    print(f'Wrote {output_path}')


def main():
    args = parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f'{args.out_dir} already exists; refusing to overwrite it.')
    with args.manifest.open(newline='', encoding='utf-8') as handle:
        manifest = list(csv.DictReader(handle))
    if not manifest:
        raise ValueError('Manifest is empty.')
    for row in manifest:
        row['building_pixel_count'] = int(row['building_pixel_count'])

    positive = sorted(
        (row for row in manifest if row['building_pixel_count'] > 0),
        key=lambda row: row['building_pixel_count'])
    empty = sorted(
        (row for row in manifest if row['building_pixel_count'] == 0),
        key=lambda row: row['stem'])
    if not positive or not empty:
        raise ValueError('Expected both building-positive and empty-label tiles.')

    selections = {
        '01_sparse_buildings.png': (positive[:args.per_sheet], 'Sparse-building candidates'),
        '02_typical_buildings.png': (
            evenly_spaced(positive, args.per_sheet), 'Building-coverage spectrum candidates'),
        '03_dense_buildings.png': (positive[-args.per_sheet:][::-1], 'Dense-building candidates'),
        '04_empty_ground_truth.png': (empty[:args.per_sheet], 'Empty-ground-truth candidates'),
    }
    for filename, (rows, title) in selections.items():
        draw_sheet(rows, title, args.visualization_dir, args.out_dir / filename)


if __name__ == '__main__':
    main()
