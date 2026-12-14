#!/usr/bin/env python3
"""Consolidate the five-dataset SegEarth-OV study from isolated results.txt files.

The script intentionally leaves experiment outputs unchanged.  It writes a
long-form CSV and a report-ready Markdown file, marking unfinished cells as
``—`` so it can be run while jobs are still in progress.
"""

import argparse
import csv
from pathlib import Path


DATASETS = ('OpenEarthMap', 'WHU Building', 'CHN6-CUG', 'LoveDA', 'WBS-SI')

FULL = {
    'OpenEarthMap': ('baseline_oem_full_rerun/results.txt',
                     'baseline_oem_full/results.txt'),
    'WHU Building': ('component_ablation/whu_full/results.txt',
                     'baseline_whu_full/results.txt'),
    'CHN6-CUG': ('baseline_chn6_full/results.txt',),
    'LoveDA': ('baseline_loveda_full/results.txt',),
    'WBS-SI': ('baseline_wbs_si_full/results.txt',),
}

COMPONENTS = {
    'OpenEarthMap': {
        'Vanilla': ('component_ablation/oem_vanilla/results.txt',),
        'SimFeatUp only': ('component_ablation/oem_simfeat_only/results.txt',),
        'Bias removal only': ('component_ablation/oem_bias_only/results.txt',),
    },
    'WHU Building': {
        'Vanilla': ('component_ablation/whu_vanilla/results.txt',),
        'SimFeatUp only': ('component_ablation/whu_simfeat_only/results.txt',),
        'Bias removal only': ('component_ablation/whu_bias_only/results.txt',),
    },
    'CHN6-CUG': {
        'Vanilla': ('component_ablation/chn6_vanilla/results.txt',),
        'SimFeatUp only': ('component_ablation/chn6_simfeat_only/results.txt',),
        'Bias removal only': ('component_ablation/chn6_bias_only/results.txt',),
    },
    'LoveDA': {
        'Vanilla': ('component_ablation/loveda_vanilla/results.txt',),
        'SimFeatUp only': ('component_ablation/loveda_simfeat_only/results.txt',),
        'Bias removal only': ('component_ablation/loveda_bias_only/results.txt',),
    },
    'WBS-SI': {
        'Vanilla': ('component_ablation/wbs_si_vanilla/results.txt',),
        'SimFeatUp only': ('component_ablation/wbs_si_simfeat_only/results.txt',),
        'Bias removal only': ('component_ablation/wbs_si_bias_only/results.txt',),
    },
}

LAMBDA = {
    'OpenEarthMap': {
        '|λ|=0.0': ('component_ablation/oem_simfeat_only/results.txt',),
        '|λ|=0.1': ('lambda_sweep/oem_lambda_01/results.txt',),
        '|λ|=0.2': ('lambda_sweep/oem_lambda_02/results.txt',),
        '|λ|=0.4': ('lambda_sweep/oem_lambda_04/results.txt',),
        '|λ|=0.5': ('lambda_sweep/oem_lambda_05/results.txt',),
    },
    'WHU Building': {
        '|λ|=0.0': ('component_ablation/whu_simfeat_only/results.txt',),
        '|λ|=0.1': ('lambda_sweep/whu_lambda_01/results.txt',),
        '|λ|=0.2': ('lambda_sweep/whu_lambda_02/results.txt',),
        '|λ|=0.4': ('lambda_sweep/whu_lambda_04/results.txt',),
        '|λ|=0.5': ('lambda_sweep/whu_lambda_05/results.txt',),
    },
    'CHN6-CUG': {
        '|λ|=0.0': ('chn6_lambda_sweep/chn6_lambda_00/results.txt',),
        '|λ|=0.1': ('chn6_lambda_sweep/chn6_lambda_01/results.txt',),
        '|λ|=0.2': ('chn6_lambda_sweep/chn6_lambda_02/results.txt',),
        '|λ|=0.4': ('chn6_lambda_sweep/chn6_lambda_04/results.txt',),
        '|λ|=0.5': ('chn6_lambda_sweep/chn6_lambda_05/results.txt',),
    },
    'LoveDA': {
        '|λ|=0.0': ('lambda_sweep/loveda_lambda_00/results.txt',),
        '|λ|=0.1': ('lambda_sweep/loveda_lambda_01/results.txt',),
        '|λ|=0.2': ('lambda_sweep/loveda_lambda_02/results.txt',),
        '|λ|=0.4': ('lambda_sweep/loveda_lambda_04/results.txt',),
        '|λ|=0.5': ('lambda_sweep/loveda_lambda_05/results.txt',),
    },
    'WBS-SI': {
        '|λ|=0.0': ('lambda_sweep/wbs_si_lambda_00/results.txt',),
        '|λ|=0.1': ('lambda_sweep/wbs_si_lambda_01/results.txt',),
        '|λ|=0.2': ('lambda_sweep/wbs_si_lambda_02/results.txt',),
        '|λ|=0.4': ('lambda_sweep/wbs_si_lambda_04/results.txt',),
        '|λ|=0.5': ('lambda_sweep/wbs_si_lambda_05/results.txt',),
    },
}

PREPROCESSING = {
    dataset: {
        'Percentile 2–98': (f'preprocessing/{prefix}_percentile/results.txt',),
        'CLAHE': (f'preprocessing/{prefix}_clahe/results.txt',),
        'Gamma 0.8': (f'preprocessing/{prefix}_gamma08/results.txt',),
    }
    for dataset, prefix in {
        'OpenEarthMap': 'oem', 'WHU Building': 'whu', 'CHN6-CUG': 'chn6',
        'LoveDA': 'loveda', 'WBS-SI': 'wbs_si',
    }.items()
}

PROMPTS = {
    dataset: {
        'Generic photo': (f'prompt_sensitivity/{prefix}_generic/results.txt',),
        'Aerial image': (f'prompt_sensitivity/{prefix}_aerial/results.txt',),
        'Satellite image': (f'prompt_sensitivity/{prefix}_satellite/results.txt',),
    }
    for dataset, prefix in {
        'OpenEarthMap': 'oem', 'WHU Building': 'whu', 'CHN6-CUG': 'chn6',
        'LoveDA': 'loveda', 'WBS-SI': 'wbs_si',
    }.items()
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--out-dir', type=Path,
                        default=Path('results/five_dataset_summary'))
    return parser.parse_args()


def read_metrics(results_root, candidates):
    for relative in candidates:
        path = results_root / relative
        if not path.is_file():
            continue
        metrics = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator and key in {'aAcc', 'mIoU', 'mAcc'}:
                metrics[key] = float(value.strip())
        if {'aAcc', 'mIoU', 'mAcc'} <= metrics.keys():
            return metrics, str(path)
        raise ValueError(f'Incomplete metrics in {path}')
    return None, ''


def cell(metrics):
    return '—' if metrics is None else f"{metrics['mIoU']:.2f}"


def markdown_table(title, columns, rows):
    # Escape literal pipe characters (for example, in |lambda|) so they are
    # rendered as text rather than as Markdown table separators.
    display_columns = [column.replace('|', r'\|') for column in columns]
    header = '| Dataset | ' + ' | '.join(display_columns) + ' |'
    divider = '|---|' + '|'.join('---:' for _ in columns) + '|'
    body = [header, divider]
    for dataset, values in rows:
        body.append('| ' + dataset + ' | ' + ' | '.join(cell(value) for value in values) + ' |')
    return f'## {title}\n\n' + '\n'.join(body) + '\n'


def main():
    args = parse_args()
    results_root = args.results_root.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    studies = [
        ('Full baseline', ['Full'], {dataset: {'Full': FULL[dataset]} for dataset in DATASETS}),
        ('Component ablation', ['Vanilla', 'SimFeatUp only', 'Bias removal only', 'Full'], COMPONENTS),
        ('Global-bias sensitivity', ['|λ|=0.0', '|λ|=0.1', '|λ|=0.2', '|λ|=0.3', '|λ|=0.4', '|λ|=0.5'], LAMBDA),
        ('Label-free preprocessing', ['No preprocessing', 'Percentile 2–98', 'CLAHE', 'Gamma 0.8'], PREPROCESSING),
        ('Prompt sensitivity', ['Default ensemble', 'Generic photo', 'Aerial image', 'Satellite image'], PROMPTS),
    ]

    csv_rows, markdown = [], ['# SegEarth-OV five-dataset study\n']
    for title, columns, mapping in studies:
        table_rows = []
        for dataset in DATASETS:
            values = []
            for setting in columns:
                candidates = (FULL[dataset] if setting in {'Full', 'No preprocessing', 'Default ensemble', '|λ|=0.3'}
                              else mapping[dataset][setting])
                metrics, source = read_metrics(results_root, candidates)
                values.append(metrics)
                row = {'study': title, 'dataset': dataset, 'setting': setting,
                       'aAcc': '', 'mIoU': '', 'mAcc': '', 'source': source}
                if metrics is not None:
                    row.update(metrics)
                csv_rows.append(row)
            table_rows.append((dataset, values))
        markdown.append(markdown_table(title + ' (mIoU)', columns, table_rows))

    csv_path = args.out_dir / 'five_dataset_results.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['study', 'dataset', 'setting', 'aAcc', 'mIoU', 'mAcc', 'source'])
        writer.writeheader()
        writer.writerows(csv_rows)
    markdown_path = args.out_dir / 'five_dataset_tables.md'
    markdown_path.write_text('\n'.join(markdown), encoding='utf-8')
    print(f'Wrote {csv_path}')
    print(f'Wrote {markdown_path}')


if __name__ == '__main__':
    main()
