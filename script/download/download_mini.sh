#!/usr/bin/env bash
# Usage: cd "$(git rev-parse --show-toplevel)" && script/download/download_mini.sh
# Check existing files only: script/download/download_mini.sh --check_only
# Paths are configured in script/download/set_env_var.sh.
set -euo pipefail

usage() {
	cat <<'EOF'
Usage: script/download/download_mini.sh [--check_only] [--help]

Run 6 grouped steps in execution order: prepare the environment, download,
validate, extract, check the results, and report disk usage for nuPlan
mini, nuPlan maps, args.json, and model.pth.
Each step prints a start message and a completion message on success.

--check_only  Run only steps 5 and 6 on existing files, without environment
              synchronization, downloads, or extraction.

Paths come from script/download/set_env_var.sh. Requires an existing
.venv, uv, wget, unzip, and sha256sum. The script runs uv sync --frozen
before using Python's JSON validator. Downloads support resume;
extraction skips existing files and preserves the ZIP archives. Mini
databases are extracted directly into DIFFUSION_PLAN_DB_DIR, ignoring
the ZIP's internal data/cache/mini directory hierarchy.
EOF
}

CHECK_ONLY=false
while [[ "$#" -gt 0 ]]; do
	case "$1" in
	--help)
		usage
		exit 0
		;;
	--check_only)
		CHECK_ONLY=true
		shift
		;;
	*)
		printf '错误：不支持的参数：%s\n' "$1" >&2
		exit 2
		;;
	esac
done

TOTAL_STEPS=6
STEP_NUMBER=0
STEP_DESCRIPTION=''

begin_step() {
	STEP_NUMBER=$((STEP_NUMBER + 1))
	STEP_DESCRIPTION="$1"
	printf '\n[%s/%s] 开始：%s\n' "$STEP_NUMBER" "$TOTAL_STEPS" "$STEP_DESCRIPTION"
}

end_step() {
	printf '[%s/%s] 完成：%s\n' "$STEP_NUMBER" "$TOTAL_STEPS" "$STEP_DESCRIPTION"
}

trap 'printf "错误：步骤 [%s/%s]（%s）在第 %s 行执行失败。\n" "$STEP_NUMBER" "$TOTAL_STEPS" "$STEP_DESCRIPTION" "$LINENO" >&2' ERR

# ----- workspace and environment configuration -----
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
WORKSPACE_ROOT="$(git rev-parse --show-toplevel)"
cd -- "$WORKSPACE_ROOT"

if [[ "$CHECK_ONLY" == false ]]; then
	begin_step '准备环境与路径，检查可用磁盘空间'
	for tool in uv wget unzip sha256sum df du; do
		if ! command -v "$tool" >/dev/null 2>&1; then
			printf '错误：缺少命令：%s\n' "$tool" >&2
			exit 1
		fi
	done

	if [[ ! -f "$WORKSPACE_ROOT/.venv/bin/activate" ]]; then
		printf '错误：缺少虚拟环境：%s/.venv/bin/activate\n' "$WORKSPACE_ROOT" >&2
		exit 1
	fi

	source "$WORKSPACE_ROOT/.venv/bin/activate"
	uv sync --frozen
	export PYTHONPATH="$WORKSPACE_ROOT:${PYTHONPATH:-}"
else
	STEP_NUMBER=4
fi
source "$WORKSPACE_ROOT/script/download/set_env_var.sh"
# ----- workspace and environment configuration -----

MINI_ZIP="$DIFFUSION_PLAN_DOWNLOADS/nuplan-v1.1_mini.zip"
MAPS_ZIP="$DIFFUSION_PLAN_DOWNLOADS/nuplan-maps-v1.0.zip"
MODEL_ARGS="$DIFFUSION_PLAN_OFFICIAL_MODEL/args.json"
MODEL_WEIGHTS="$DIFFUSION_PLAN_OFFICIAL_MODEL/model.pth"
MODEL_SHA256='7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45'
NUPLAN_URL='https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1'
MODEL_URL='https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main'

if [[ "$CHECK_ONLY" == false ]]; then
	printf '下载目录：%s\n数据库目录：%s\n地图目录：%s\n模型目录：%s\n' \
		"$DIFFUSION_PLAN_DOWNLOADS" "$DIFFUSION_PLAN_DB_DIR" \
		"$NUPLAN_MAPS_ROOT" "$DIFFUSION_PLAN_OFFICIAL_MODEL"
	df -h "$DIFFUSION_PLAN_DOWNLOADS" "$NUPLAN_DATA_ROOT"
	end_step

	begin_step '下载数据集、地图和官方模型文件（支持断点续传）'
	wget -c --show-progress -O "$MINI_ZIP" "$NUPLAN_URL/nuplan-v1.1_mini.zip"
	wget -c --show-progress -O "$MAPS_ZIP" "$NUPLAN_URL/nuplan-maps-v1.0.zip"
	wget -c --show-progress -O "$MODEL_ARGS" "$MODEL_URL/args.json"
	wget -c --show-progress -O "$MODEL_WEIGHTS" "$MODEL_URL/model.pth"
	end_step

	begin_step '校验 ZIP 完整性、模型 SHA-256 和 JSON 格式'
	unzip -tq "$MINI_ZIP"
	unzip -tq "$MAPS_ZIP"
	printf '%s  %s\n' "$MODEL_SHA256" "$MODEL_WEIGHTS" | sha256sum --check
	python -m json.tool "$MODEL_ARGS" >/dev/null
	end_step

	begin_step '解压数据集和地图（跳过已有文件，保留压缩包）'
	# -j strips the archive's internal path; the configured directory is final.
	mkdir -p "$DIFFUSION_PLAN_DB_DIR"
	unzip -n -j "$MINI_ZIP" 'data/cache/mini/*.db' -d "$DIFFUSION_PLAN_DB_DIR"
	unzip -n "$MINI_ZIP" LICENSE -d "$NUPLAN_DATA_ROOT"
	unzip -n "$MAPS_ZIP" -d "$NUPLAN_DATA_ROOT"
	end_step
fi

begin_step '检查 64 个数据库、4 个城市地图及模型文件'
shopt -s nullglob
db_files=("$DIFFUSION_PLAN_DB_DIR"/*.db)
if [[ "${#db_files[@]}" -ne 64 ]]; then
	printf '错误：期望 64 个数据库，实际 %s 个。请检查：%s\n' \
		"${#db_files[@]}" "$DIFFUSION_PLAN_DB_DIR" >&2
	exit 1
fi
for db_file in "${db_files[@]}"; do
	if [[ ! -f "$db_file" || ! -s "$db_file" ]]; then
		printf '错误：数据库不存在或为空：%s\n' "$db_file" >&2
		exit 1
	fi
done

MAP_INDEX="$NUPLAN_MAPS_ROOT/nuplan-maps-v1.0.json"
if [[ ! -f "$MAP_INDEX" || ! -s "$MAP_INDEX" ]]; then
	printf '错误：地图索引不存在或为空：%s\n' "$MAP_INDEX" >&2
	exit 1
fi

cities=(
	sg-one-north
	us-ma-boston
	us-nv-las-vegas-strip
	us-pa-pittsburgh-hazelwood
)
for city in "${cities[@]}"; do
	map_files=("$NUPLAN_MAPS_ROOT/$city"/*/map.gpkg)
	if [[ "${#map_files[@]}" -eq 0 ]]; then
		printf '错误：缺少城市地图：%s\n' "$city" >&2
		exit 1
	fi
	for map_file in "${map_files[@]}"; do
		if [[ ! -f "$map_file" || ! -s "$map_file" ]]; then
			printf '错误：城市地图不存在或为空：%s\n' "$map_file" >&2
			exit 1
		fi
	done
done

for model_file in "$MODEL_ARGS" "$MODEL_WEIGHTS"; do
	if [[ ! -f "$model_file" || ! -s "$model_file" ]]; then
		printf '错误：模型文件不存在或为空：%s\n' "$model_file" >&2
		exit 1
	fi
done

printf '数据库检查通过：%s 个 .db 文件\n' "${#db_files[@]}"
printf '地图索引检查通过：nuplan-maps-v1.0.json\n'
printf '城市地图检查通过：%s 个城市\n' "${#cities[@]}"
printf '模型文件检查通过：args.json 和 model.pth\n\n'
end_step

begin_step '统计下载包、数据和模型的磁盘占用'
du -sh "$DIFFUSION_PLAN_DOWNLOADS" "$NUPLAN_DATA_ROOT" "$DIFFUSION_PLAN_OFFICIAL_MODEL"
end_step
if [[ "$CHECK_ONLY" == true ]]; then
	printf '\n第 5、6 步已完成。\n'
else
	printf '\n全部 %s 个步骤已完成。\n' "$TOTAL_STEPS"
fi
