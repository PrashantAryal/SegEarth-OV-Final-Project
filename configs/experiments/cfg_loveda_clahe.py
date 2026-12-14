_base_ = '../cfg_loveda.py'

test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/clahe/LoveDA/img_dir/val')))
