_base_ = '../cfg_openearthmap.py'

# CLIP patch features only: no SimFeatUp and no CLS-token bias removal.
model = dict(feature_up=False, cls_token_lambda=0.0)
