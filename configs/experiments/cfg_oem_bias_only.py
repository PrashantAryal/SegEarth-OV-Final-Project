_base_ = '../cfg_openearthmap.py'

# Isolates the contribution of CLS-token bias removal.
model = dict(feature_up=False, cls_token_lambda=-0.3)
