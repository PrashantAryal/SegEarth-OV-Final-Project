_base_ = './base_config.py'

# Full SegEarth-OV at the paper default setting, evaluated on a fixed,
# reproducible 500-tile RAMP Cox's Bazar subset (seed 20261202).
model = dict(
    name_path='./configs/cls_ramp_coxs_bazar.txt',
    prob_thd=0.6,
)

dataset_type = 'RAMPCoxsBazarDataset'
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
        data_prefix=dict(
            img_path='data/RAMP-CoxsBazar/prepared/n500_seed20261202/image',
            seg_map_path='data/RAMP-CoxsBazar/prepared/n500_seed20261202/label_cvt'),
        pipeline=test_pipeline))
