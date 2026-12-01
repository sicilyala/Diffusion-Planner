#!/usr/bin/env bash
# Usage: bash script/data_processing/prepare_mini.sh --output_path output/data_processing/prepare_mini/example
set -euo pipefail
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
DATA_PATH="data/nuPlan/v1.1_mini"
MAP_PATH="data/nuPlan/maps"
OUTPUT_PATH=""
SEED=3407
while (($#)); do
	case "$1" in
	--help)
		cat <<'HELP'
Usage: bash script/data_processing/prepare_mini.sh [named options]
Split mini scenes 70/15/15 and prepare one window per valid scene for train, validation and test. No CUDA required.
--data_path PATH    Raw mini databases (default: data/nuPlan/v1.1_mini)
--map_path PATH     Source maps (default: data/nuPlan/maps)
--output_path PATH  Exact new dataset directory (default: output/data_processing/prepare_mini/YYYYMMDD_HHMMSS)
--seed INT          Split and window seed (default: 3407)
HELP
		exit 0
		;;
	--data_path | --map_path | --output_path | --seed)
		[[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
			echo "Missing value for $1" >&2
			exit 2
		}
		case "$1" in
		--data_path) DATA_PATH="$2" ;;
		--map_path) MAP_PATH="$2" ;;
		--output_path) OUTPUT_PATH="$2" ;;
		--seed) SEED="$2" ;;
		esac
		shift 2
		;;
	*)
		echo "Unsupported argument: $1" >&2
		exit 2
		;;
	esac
done
[[ "$SEED" =~ ^[0-9]+$ ]] || {
	echo 'Seed must be a nonnegative integer' >&2
	exit 2
}
cd "$WORKSPACE_ROOT"
DATA_PATH="$(realpath -m -- "$DATA_PATH")"
MAP_PATH="$(realpath -m -- "$MAP_PATH")"
OUTPUT_PATH="${OUTPUT_PATH:-output/data_processing/prepare_mini/$(date +%Y%m%d_%H%M%S)}"
OUTPUT_PATH="$(realpath -m -- "$OUTPUT_PATH")"
case "$OUTPUT_PATH/" in
"$WORKSPACE_ROOT/data/"* | "$DATA_PATH/"* | "$MAP_PATH/"*)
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
echo "Dataset directory: $OUTPUT_PATH"
source "$WORKSPACE_ROOT/.venv/bin/activate"
uv sync --frozen
export PYTHONPATH="$WORKSPACE_ROOT/src:$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python -m src.data_processing.prepare_mini --work_space "$WORKSPACE_ROOT" \
	--data_path "$DATA_PATH" --map_path "$MAP_PATH" --output_path "$OUTPUT_PATH" --seed "$SEED"
