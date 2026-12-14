_base_ = './base_config.py'

# Same SegEarth-OV method settings as the repository WBS-SI configuration.
model = dict(
    name_path='./configs/cls_wbs-si.txt',
    prob_thd=0.6,
)

dataset_type = 'WaterDataset'
data_root = ''

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(448, 448), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='tools/dataset_converters/wbs-si_val.txt',
        seg_map_suffix='.png',
        data_prefix=dict(
            img_path='data/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Images',
            seg_map_path='data/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Masks_cvt_png'),
        pipeline=test_pipeline))
