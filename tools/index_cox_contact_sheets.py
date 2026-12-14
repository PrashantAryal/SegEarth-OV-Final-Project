#!/usr/bin/env python3
"""Write a full-stem index for the four Cox's Bazar contact sheets.

The index maps a visual sheet position (1--25, row, column) to its full tile
stem, ground-truth building coverage, and previously measured Building IoU.
It allows exact tile selection without placing labels inside the clean figures.
"""

import argparse
import csv
from pathlib import Path


def evenly_spaced(items, count):
    if len(items) <= count:
        return items
    indexes = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[i] for i in indexes]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--metrics-csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-sheet', type=int, default=25)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f'Output already exists: {args.out}')
    with args.manifest.open(newline='', encoding='utf-8') as handle:
        manifest = list(csv.DictReader(handle))
    with args.metrics_csv.open(newline='', encoding='utf-8') as handle:
        metrics = {row['stem']: row for row in csv.DictReader(handle)}

    for row in manifest:
        row['building_pixel_count'] = int(row['building_pixel_count'])
        if row['stem'] not in metrics:
            raise ValueError(f"Missing prediction metric for {row['stem']}")
    positive = sorted((row for row in manifest if row['building_pixel_count'] > 0),
                      key=lambda row: row['building_pixel_count'])
    empty = sorted((row for row in manifest if row['building_pixel_count'] == 0),
                   key=lambda row: row['stem'])
    sheets = {
        'sparse': positive[:args.per_sheet],
        'typical': evenly_spaced(positive, args.per_sheet),
        'dense': positive[-args.per_sheet:][::-1],
        'empty': empty[:args.per_sheet],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as handle:
        fields = ('sheet', 'position', 'row', 'column', 'stem',
                  'building_pixel_count', 'building_iou')
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sheet, rows in sheets.items():
            for index, row in enumerate(rows, start=1):
                writer.writerow({
                    'sheet': sheet,
                    'position': index,
                    'row': (index - 1) // 5 + 1,
                    'column': (index - 1) % 5 + 1,
                    'stem': row['stem'],
                    'building_pixel_count': row['building_pixel_count'],
                    'building_iou': metrics[row['stem']]['building_iou'],
                })
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
