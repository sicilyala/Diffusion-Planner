# User workflows

- `data_processing/prepare_mini.sh`: Split nuPlan mini scenes and prepare reusable training, validation, and test samples without CUDA.
- `training/mini_polit.sh`: Train a prepared mini dataset on one GPU, select the best EMA model by validation ADE, and evaluate the test split.
