_base_ = '../cfg_wbs-si_lossless.py'

# Full SegEarth-OV; only the label-free input preprocessing is changed.
test_dataloader = dict(dataset=dict(data_prefix=dict(
    img_path='data/preprocessed/percentile/water-body-segmentation-in-satellite-images/WaterBodiesDatasetPreprocessed/WaterBodiesDatasetPreprocessed/Images')))
