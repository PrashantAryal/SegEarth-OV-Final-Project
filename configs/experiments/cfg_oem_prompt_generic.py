_base_ = '../cfg_openearthmap.py'

# Preserve class aliases; alter only the single text-template wrapper.
model = dict(prompt_templates=['a photo of {class_name}.'])
