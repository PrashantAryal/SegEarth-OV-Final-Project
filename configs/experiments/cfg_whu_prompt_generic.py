_base_ = '../cfg_whu_aerial.py'

# Preserve class aliases; alter only the single text-template wrapper.
model = dict(prompt_templates=['a photo of {class_name}.'])
