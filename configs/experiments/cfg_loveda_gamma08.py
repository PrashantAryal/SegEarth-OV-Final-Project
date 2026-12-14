_base_ = '../cfg_loveda.py'

test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/gamma08/LoveDA/img_dir/val')))
