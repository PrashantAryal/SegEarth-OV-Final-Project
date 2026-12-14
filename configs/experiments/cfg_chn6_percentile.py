_base_ = '../cfg_chn6-cug.py'

# Full SegEarth-OV; only the label-free input preprocessing is changed.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/percentile/CHN6-CUG/val/image_cvt')))
