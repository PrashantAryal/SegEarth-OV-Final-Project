_base_ = '../cfg_openearthmap.py'

# Full SegEarth-OV; CLAHE is applied to CIELAB luminance only.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/clahe/OpenEarthMap/img_dir/val')))
