_base_ = '../cfg_chn6-cug.py'

# Full SegEarth-OV; CLAHE is applied to CIELAB luminance only.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/clahe/CHN6-CUG/val/image_cvt')))
