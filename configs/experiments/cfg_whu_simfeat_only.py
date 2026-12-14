_base_ = '../cfg_whu_aerial.py'

# Isolates the contribution of SimFeatUp.
model = dict(feature_up=True, cls_token_lambda=0.0)
