_base_ = '../cfg_chn6-cug.py'

# Sweep the magnitude of global class-token bias removal.
model = dict(cls_token_lambda=-0.5)
