#!/usr/bin/env bash
# Usage: bash script/training/mini_polit.sh --dataset_path output/data_processing/prepare_mini/example
set -euo pipefail
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
DATASET_PATH=""
OUTPUT_PATH=""
TRAIN_EPOCHS=200
BATCH_SIZE=16
LEARNING_RATE=0.0001
NUM_WORKERS=8
SEED=3407
GPU_ID=0
while (($#)); do
	case "$1" in
	--help)
		cat <<'HELP'
Usage: bash script/training/mini_polit.sh [named options]
Train a prepared mini dataset; select best EMA by validation ADE; evaluate the test split once.
Stop after 10 consecutive epochs without a new best training loss or validation ADE.
--dataset_path PATH    Completed prepare_mini dataset directory (required)
--output_path PATH     Exact new run directory (default: output/training/mini_polit/YYYYMMDD_HHMMSS)
--train_epochs INT    Maximum epochs (default: 200)
--batch_size INT      Batch size (default: 16)
--learning_rate FLOAT Learning rate (default: 0.0001)
--num_workers INT     DataLoader workers CPU (default: 8)
--seed INT            Random seed (default: 3407)
--gpu_id INT          Physical CUDA device (default: 0)
HELP
		exit 0
		;;
	--dataset_path | --output_path | --train_epochs | --batch_size | --learning_rate | --num_workers | --seed | --gpu_id)
		[[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
			echo "Missing value for $1" >&2
			exit 2
		}
		case "$1" in
		--dataset_path) DATASET_PATH="$2" ;;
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
[[ -n "$DATASET_PATH" ]] || {
	echo '--dataset_path is required; run script/data_processing/prepare_mini.sh first' >&2
	exit 2
}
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
DATASET_PATH="$(realpath -m -- "$DATASET_PATH")"
[[ -d "$DATASET_PATH" ]] || {
	echo "Dataset directory does not exist: $DATASET_PATH" >&2
	exit 2
}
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
case "$OUTPUT_PATH/" in
"$DATASET_PATH/"*)
	echo 'Output must be outside the input dataset' >&2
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
	--dataset_path "$DATASET_PATH" --output_path "$OUTPUT_PATH" \
	--train_epochs "$TRAIN_EPOCHS" --batch_size "$BATCH_SIZE" \
	--learning_rate "$LEARNING_RATE" --num_workers "$NUM_WORKERS" --seed "$SEED" --gpu_id "$GPU_ID"
