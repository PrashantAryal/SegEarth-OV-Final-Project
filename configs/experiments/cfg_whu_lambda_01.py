_base_ = '../cfg_whu_aerial.py'

# Sweep the magnitude of global class-token bias removal.
model = dict(cls_token_lambda=-0.1)
