_base_ = '../cfg_wbs-si_lossless.py'

test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/gamma08/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Images')))
