_base_ = '../cfg_whu_aerial.py'

# Full SegEarth-OV; only the label-free input preprocessing is changed.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/percentile/WHU-BD/val/image')))
