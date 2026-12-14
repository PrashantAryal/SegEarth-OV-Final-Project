_base_ = './base_config.py'

# Zero-shot evaluation on DeepGlobe's publicly labelled training partition.
# The public validation and test splits do not include masks.
model = dict(
    name_path='./configs/cls_deepglobe_landcover.txt',
    prob_thd=0.1,
)

dataset_type = 'DeepGlobeLandCoverDataset'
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
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        reduce_zero_label=False,
        data_prefix=dict(
            img_path='data/DeepGlobe-LandCover/prepared/labeled_train803/image',
            seg_map_path='data/DeepGlobe-LandCover/prepared/labeled_train803/label_cvt'),
        pipeline=test_pipeline))
