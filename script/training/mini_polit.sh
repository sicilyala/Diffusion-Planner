#!/usr/bin/env bash
# Usage: bash script/training/mini_polit.sh
set -euo pipefail
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
DATA_PATH="data/nuPlan/v1.1_mini"
MAP_PATH="data/nuPlan/maps"
OUTPUT_PATH=""
TRAIN_EPOCHS=5
BATCH_SIZE=8
LEARNING_RATE=0.0001
NUM_WORKERS=2
SEED=3407
GPU_ID=0
while (($#)); do
	case "$1" in
	--help)
		cat <<'HELP'
Usage: bash script/training/mini_polit.sh [named options]
Split all mini scenes 70/15/15; select one window per valid scene; train on train windows; select best EMA by validation ADE.
--data_path PATH       Raw mini databases (default: data/nuPlan/v1.1_mini)
--map_path PATH        Source maps (default: data/nuPlan/maps)
--output_path PATH     Exact new run directory (default: output/training/mini_polit/YYYYMMDD_HHMMSS)
--train_epochs INT    Epochs (default: 5)
--batch_size INT      Batch size (default: 8)
--learning_rate FLOAT Learning rate (default: 0.0001)
--num_workers INT     DataLoader workers (default: 2)
--seed INT            Random seed (default: 3407)
--gpu_id INT          Physical CUDA device (default: 0)
HELP
		exit 0
		;;
	--data_path | --map_path | --output_path | --train_epochs | --batch_size | --learning_rate | --num_workers | --seed | --gpu_id)
		[[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
			echo "Missing value for $1" >&2
			exit 2
		}
		case "$1" in
		--data_path) DATA_PATH="$2" ;; --map_path) MAP_PATH="$2" ;;
		--output_path) OUTPUT_PATH="$2" ;; --train_epochs) TRAIN_EPOCHS="$2" ;;
		--batch_size) BATCH_SIZE="$2" ;; --learning_rate) LEARNING_RATE="$2" ;;
		--num_workers) NUM_WORKERS="$2" ;; --seed) SEED="$2" ;; --gpu_id) GPU_ID="$2" ;;
		esac
		shift 2
		;;
	*)
		echo "Unsupported argument: $1" >&2
		exit 2
		;;
	esac
done
for value in "$TRAIN_EPOCHS" "$BATCH_SIZE"; do
	[[ "$value" =~ ^[0-9]+$ && "$value" -gt 0 ]] || {
		echo 'Epochs and batch size must be positive integers' >&2
		exit 2
	}
done
[[ "$TRAIN_EPOCHS" -ge 2 ]] || {
	echo 'mini training requires at least 2 epochs for the original warmup scheduler' >&2
	exit 2
}
for value in "$NUM_WORKERS" "$SEED" "$GPU_ID"; do
	[[ "$value" =~ ^[0-9]+$ ]] || {
		echo 'Workers, seed and GPU ID must be nonnegative integers' >&2
		exit 2
	}
done
[[ "$LEARNING_RATE" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] && awk -v rate="$LEARNING_RATE" 'BEGIN {exit !(rate > 0)}' || {
	echo 'Learning rate must be positive' >&2
	exit 2
}
cd "$WORKSPACE_ROOT"
OUTPUT_PATH="${OUTPUT_PATH:-output/training/mini_polit/$(date +%Y%m%d_%H%M%S)}"
OUTPUT_PATH="$(realpath -m -- "$OUTPUT_PATH")"
case "$OUTPUT_PATH/" in
"$WORKSPACE_ROOT/data/"*)
	echo 'Output must be outside source data' >&2
	exit 2
	;;
"$WORKSPACE_ROOT/"?*) ;;
*)
	echo 'Output must be a directory inside the repository' >&2
	exit 2
	;;
esac
mkdir -p -- "$(dirname -- "$OUTPUT_PATH")"
mkdir -- "$OUTPUT_PATH"
exec > >(tee "$OUTPUT_PATH/run.log") 2>&1
echo "Run directory: $OUTPUT_PATH"
source "$WORKSPACE_ROOT/.venv/bin/activate"

uv sync --frozen
export PYTHONPATH="$WORKSPACE_ROOT/src:$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1
python -m src.training.mini_polit --work_space "$WORKSPACE_ROOT" \
	--data_path "$DATA_PATH" --map_path "$MAP_PATH" --output_path "$OUTPUT_PATH" \
	--train_epochs "$TRAIN_EPOCHS" --batch_size "$BATCH_SIZE" \
	--learning_rate "$LEARNING_RATE" --num_workers "$NUM_WORKERS" --seed "$SEED" --gpu_id "$GPU_ID"
