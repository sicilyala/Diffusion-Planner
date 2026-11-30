#!/usr/bin/env bash
# Usage: bash script/data_processing/data_process.sh
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
cd -- "$WORKSPACE_ROOT"
export PYTHONPATH="$WORKSPACE_ROOT/src:$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="REPLACE_WITH_NUPLAN_DATA_PATH" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="REPLACE_WITH_NUPLAN_MAP_PATH" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")

TRAIN_SET_PATH="REPLACE_WITH_TRAIN_SET_PATH" # preprocess training data
###################################

python -m src.data_processing.data_process \
--data_path "$NUPLAN_DATA_PATH" \
--map_path "$NUPLAN_MAP_PATH" \
--save_path "$TRAIN_SET_PATH" \
--total_scenarios 1000000
