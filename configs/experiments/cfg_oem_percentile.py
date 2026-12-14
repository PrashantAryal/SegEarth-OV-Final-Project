_base_ = '../cfg_openearthmap.py'

# Full SegEarth-OV; only the label-free input preprocessing is changed.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/percentile/OpenEarthMap/img_dir/val')))
