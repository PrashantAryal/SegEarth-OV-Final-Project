_base_ = '../cfg_chn6-cug.py'

# Full SegEarth-OV; fixed gamma=0.8 brightening.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/gamma08/CHN6-CUG/val/image_cvt')))
