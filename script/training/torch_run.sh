#!/usr/bin/env bash
# Usage: bash script/training/torch_run.sh
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
cd -- "$WORKSPACE_ROOT"
export PYTHONPATH="$WORKSPACE_ROOT/src:$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

###################################
# User Configuration Section
###################################
RUN_PYTHON_PATH="REPLACE_WITH_PYTHON_PATH" # python path (e.g., "/home/xxx/anaconda3/envs/diffusion_planner/bin/python")

# Set training data path
TRAIN_SET_PATH="REPLACE_WITH_TRAIN_SET_PATH"           # preprocess data using script/data_processing/data_process.sh
TRAIN_SET_LIST_PATH="REPLACE_WITH_TRAIN_SET_LIST_PATH" # generated list: config/diffusion_planner_training.json
###################################

sudo -E "$RUN_PYTHON_PATH" -m torch.distributed.run --nnodes 1 --nproc-per-node 8 --standalone --module src.training.train_predictor \
	--train_set "$TRAIN_SET_PATH" \
	--train_set_list "$TRAIN_SET_LIST_PATH"
