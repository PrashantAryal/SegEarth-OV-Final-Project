_base_ = '../cfg_chn6-cug.py'

# Preserve class aliases; alter only the single text-template wrapper.
model = dict(prompt_templates=['a photo of {class_name}.'])
