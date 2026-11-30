"""Usage: python -m src.training.mini_polit --work_space . --data_path data/nuPlan/v1.1_mini --map_path data/nuPlan/maps --output_path output/training/mini_polit

Outputs: scene splits, selected windows, training NPZ files, metrics and checkpoints.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import random
import sqlite3
from typing import Any, Iterator
from unittest.mock import patch

from src.common.logger_setup import (
    LOG_DEBUG,
    LOG_ERROR,
    LOG_INFO,
    LOG_WARNING,
    setup_logger,
)

LOGGER = setup_logger(__name__)
CONNECT = sqlite3.connect
SPLITS = ("train", "validation", "test")


def read_connection(path: Path) -> sqlite3.Connection:
    connection = CONNECT(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


@contextmanager
def readonly_sdk() -> Iterator[None]:
    """Read source databases safely and handle nullable fields in the pinned SDK."""
    from nuplan.common.maps.nuplan_map import (
        lane,
        roadblock,
        roadblock_connector,
        utils,
    )
    from nuplan.database.nuplan_db.lidar_pc import LidarPc

    def matching_rows(elements: Any, column_label: str, desired_value: str) -> Any:
        # Baseline paths belong to either a lane or a connector; the other ID is NULL.
        valid = elements.loc[elements[column_label].notna()]
        return valid.loc[valid[column_label].astype(int) == int(desired_value)]

    def lidar_from_row(cls: type[LidarPc], row: sqlite3.Row) -> LidarPc:
        keys = set(row.keys())
        tokens: dict[str, Any] = {
            key: row[key].hex() if key in keys and row[key] is not None else None
            for key in (
                "token",
                "next_token",
                "prev_token",
                "ego_pose_token",
                "lidar_token",
                "scene_token",
            )
        }
        return cls(
            **tokens,
            filename=row["filename"] if "filename" in keys else None,
            timestamp=row["timestamp"] if "timestamp" in keys else None,
        )

    def connect(database: str, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs["uri"] = True
        connection = CONNECT(
            Path(database).resolve().as_uri() + "?mode=ro", *args, **kwargs
        )
        connection.execute("PRAGMA query_only=ON")
        return connection

    with ExitStack() as stack:
        stack.enter_context(patch("sqlite3.connect", connect))
        stack.enter_context(
            patch.object(LidarPc, "from_db_row", classmethod(lidar_from_row))
        )
        # These SDK modules import the helper by value, so patch their aliases too.
        for module in (utils, lane, roadblock, roadblock_connector):
            stack.enter_context(
                patch.object(module, "get_all_rows_with_value", matching_rows)
            )
        yield


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def select_scenes(
    data_path: Path, seed: int, ratios: list[float]
) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    files = sorted(data_path.glob("*.db"))
    if not files:
        raise ValueError(f"No databases under {data_path}")
    for database in files:
        connection = read_connection(database)
        try:
            rows = connection.execute("""SELECT hex(s.token), l.location,
                MIN(p.timestamp), MAX(p.timestamp) FROM scene s
                JOIN log l ON s.log_token=l.token LEFT JOIN lidar_pc p ON p.scene_token=s.token
                GROUP BY s.token ORDER BY s.token""").fetchall()
            for token, city, start, end in rows:
                scenes.append(
                    dict(
                        database=database.name,
                        scene_token=token.lower(),
                        city=city,
                        scene_start_us=start,
                        scene_end_us=end,
                    )
                )
        finally:
            connection.close()
    LOG_DEBUG("Discovered %d scenes from %d databases", len(scenes), len(files))
    random.Random(seed).shuffle(scenes)
    # Floor train, round validation, and assign the remainder to test.
    train_size = math.floor(len(scenes) * ratios[0])
    validation_size = round(len(scenes) * ratios[1])
    sizes = [train_size, validation_size, len(scenes) - train_size - validation_size]
    window_rng = random.Random(seed + 1)
    offset = 0
    for split, size in zip(SPLITS, sizes):
        for scene in scenes[offset : offset + size]:
            scene.update(split=split, window=None, status="no_window")
            connection = read_connection(data_path / scene["database"])
            try:
                candidates = connection.execute(
                    """WITH frames AS (
                        SELECT token, timestamp,
                        ROW_NUMBER() OVER (ORDER BY timestamp, token) AS frame_number,
                        COUNT(*) OVER () AS frame_count
                        FROM lidar_pc WHERE scene_token=?)
                    SELECT hex(token), timestamp FROM frames
                    WHERE timestamp>=? AND timestamp<=?
                    AND frame_number>40 AND frame_number<=frame_count-160
                    ORDER BY timestamp, token""",
                    (
                        bytes.fromhex(scene["scene_token"]),
                        (scene["scene_start_us"] or 0) + 2_000_000,
                        (scene["scene_end_us"] or 0) - 8_000_000,
                    ),
                ).fetchall()
            finally:
                connection.close()
            if candidates:
                token, timestamp = window_rng.choice(candidates)
                scene.update(
                    status="selected",
                    window=dict(
                        token=token.lower(),
                        anchor_us=timestamp,
                        start_us=timestamp - 2_000_000,
                        end_us=timestamp + 8_000_000,
                    ),
                )
            else:
                scene["reason"] = (
                    "No anchor with 2 seconds history and 8 seconds future inside scene"
                )
        offset += size
    return scenes


def mirror_maps(source: Path, target: Path, version: str) -> None:
    target.mkdir()
    metadata_path = source / f"{version}.json"
    metadata = json.loads(metadata_path.read_text())
    (target / metadata_path.name).symlink_to(metadata_path)
    for city, information in metadata.items():
        relative = Path(city) / information["version"] / "map.gpkg"
        if not (source / relative).is_file():
            raise FileNotFoundError(source / relative)
        (target / relative).parent.mkdir(parents=True)
        (target / relative).symlink_to(source / relative)


def check_npz(path: Path, model_args: argparse.Namespace) -> None:
    import numpy as np

    shapes = {
        "ego_current_state": (10,),
        "ego_agent_future": (model_args.future_len, 3),
        "neighbor_agents_past": (
            model_args.agent_num,
            model_args.time_len,
            model_args.agent_state_dim,
        ),
        "neighbor_agents_future": (model_args.agent_num, model_args.future_len, 3),
        "static_objects": (
            model_args.static_objects_num,
            model_args.static_objects_state_dim,
        ),
        "lanes": (model_args.lane_num, model_args.lane_len, model_args.lane_state_dim),
        "route_lanes": (
            model_args.route_num,
            model_args.route_len,
            model_args.route_state_dim,
        ),
        "lanes_speed_limit": (model_args.lane_num, 1),
        "lanes_has_speed_limit": (model_args.lane_num, 1),
        "route_lanes_speed_limit": (model_args.route_num, 1),
        "route_lanes_has_speed_limit": (model_args.route_num, 1),
    }
    with np.load(path, allow_pickle=False) as data:
        for key, shape in shapes.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError(
                    f"Invalid {key}: expected {shape}, got {data[key].shape}"
                )


def prepare(
    scenes: list[dict[str, Any]],
    data_path: Path,
    run: Path,
    config: dict[str, Any],
    model_args: argparse.Namespace,
) -> dict[str, list[str]]:
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import (
        NuPlanScenario,
    )
    from diffusion_planner.data_process.data_processor import DataProcessor

    cache = run / "samples"
    cache.mkdir()
    from copy import copy

    processor_args = copy(model_args)
    processor_args.save_path = str(cache)
    processor = DataProcessor(processor_args)
    names: dict[str, list[str]] = {"train": [], "validation": []}
    for index, scene in enumerate(scenes):
        if scene["split"] not in names or scene["window"] is None:
            continue
        window = scene["window"]
        city = (
            "us-nv-las-vegas-strip" if scene["city"] == "las_vegas" else scene["city"]
        )
        try:
            with readonly_sdk():
                scenario = NuPlanScenario(
                    str(run),
                    str(data_path / scene["database"]),
                    window["token"],
                    window["anchor_us"],
                    "unknown",
                    str(run / "maps"),
                    config["map_version"],
                    city,
                    None,
                    get_pacifica_parameters(),
                )
                past = list(scenario.get_ego_past_trajectory(0, 2, 20))
                future = list(scenario.get_ego_future_trajectory(0, 8, 80))
                timestamps = [state.time_point.time_us for state in past + future]
                if len(past) != 20 or len(future) != 80:
                    raise ValueError("Incomplete sampled trajectory")
                connection = read_connection(data_path / scene["database"])
                try:
                    observed = connection.execute(
                        """SELECT DISTINCT hex(scene_token) FROM lidar_pc
                        WHERE timestamp>=? AND timestamp<=?""",
                        (min(timestamps), max(timestamps)),
                    ).fetchall()
                finally:
                    connection.close()
                if {row[0].lower() for row in observed} != {scene["scene_token"]}:
                    raise ValueError("Sampled history/future crosses scene boundary")
                if (
                    min(timestamps) < scene["scene_start_us"]
                    or max(timestamps) > scene["scene_end_us"]
                ):
                    raise ValueError("Sampled timestamps outside scene")
                processor.work([scenario])
            name = f"{city}_{window['token']}.npz"
            check_npz(cache / name, model_args)
            names[scene["split"]].append(name)
            scene.update(
                status="prepared",
                sample=name,
                sampled_start_us=min(timestamps),
                sampled_end_us=max(timestamps),
            )
        except Exception as error:
            scene.update(status="failed", reason=f"{type(error).__name__}: {error}")
            LOG_WARNING("Scene %s: %s", scene["scene_token"], scene["reason"])
        if index % 50 == 0:
            LOG_INFO(
                "Processed scene %d/%d; usable train/validation samples %d",
                index + 1,
                len(scenes),
                sum(map(len, names.values())),
            )
    return names


def model_arguments(
    args: argparse.Namespace, run: Path, config: dict[str, Any]
) -> argparse.Namespace:
    from src.training.train_predictor import get_args as training_args

    return training_args(
        [
            "--train_set",
            str(run / "samples"),
            "--train_set_list",
            str(run / "train_files.json"),
            "--save_dir",
            str(run),
            "--name",
            "mini_polit",
            "--normalization_file_path",
            str(Path(args.work_space) / config["normalization_file"]),
            "--ddp",
            "false",
            "--batch_size",
            str(args.batch_size),
            "--train_epochs",
            str(args.train_epochs),
            "--learning_rate",
            str(args.learning_rate),
            "--num_workers",
            str(args.num_workers),
            "--warm_up_epoch",
            "2",
            "--seed",
            str(args.seed),
        ]
    )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nuPlan mini scene split and single-GPU training"
    )
    for name in ("work_space", "data_path", "map_path", "output_path"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--train_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()
    if (
        args.train_epochs < 2
        or args.batch_size < 1
        or min(args.num_workers, args.seed, args.gpu_id) < 0
    ):
        parser.error("Invalid integer option")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    return args


def main() -> None:
    args = get_args()
    root = Path(args.work_space).resolve()
    data_path = (root / args.data_path).resolve()
    map_path = (root / args.map_path).resolve()
    output = (root / args.output_path).resolve()
    if not output.is_relative_to(root) or output.is_relative_to(
        (root / "data").resolve()
    ):
        raise ValueError("Output must be inside repository and outside source data")
    if not output.is_dir():
        raise ValueError("Run directory must be created by the Shell launcher")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run on hkpc with GPU device access")
    # Execute a real kernel before expensive preprocessing.
    (torch.ones(2, device="cuda") * 2).sum().item()
    config = json.loads((root / "config/training/mini_polit.json").read_text())
    run = output
    for key, folder in (
        ("WANDB_CACHE_DIR", "wandb_cache"),
        ("WANDB_CONFIG_DIR", "wandb_config"),
        ("WANDB_DATA_DIR", "wandb_data"),
    ):
        os.environ[key] = str(run / folder)
    write_json(
        run / "args.json",
        dict(vars(args), configuration=config, device=torch.cuda.get_device_name(0)),
    )
    LOG_INFO("Run directory: %s", run)
    scenes = select_scenes(data_path, args.seed, config["split_ratios"])
    for split in SPLITS:
        write_json(
            run / f"{split}_scenes.json",
            [scene for scene in scenes if scene["split"] == split],
        )
    mirror_maps(map_path, run / "maps", config["map_version"])
    model_args = model_arguments(args, run, config)
    names = prepare(scenes, data_path, run, config, model_args)
    for split in SPLITS:
        write_json(
            run / f"{split}_scenes.json",
            [scene for scene in scenes if scene["split"] == split],
        )
    for split, files in names.items():
        write_json(run / f"{split}_files.json", files)
    summary = dict(
        completed=False,
        scene_count=len(scenes),
        splits=dict(Counter(scene["split"] for scene in scenes)),
        statuses=dict(Counter(scene["status"] for scene in scenes)),
        train_samples=len(names["train"]),
        validation_samples=len(names["validation"]),
    )
    write_json(run / "summary.json", summary)
    try:
        from src.training.train_predictor import model_training
        from src.training.validation import BestValidation

        if len(names["train"]) < args.batch_size:
            raise ValueError("Train samples must fill at least one batch")
        selection = BestValidation(run, model_args)
        try:
            model_training(model_args, epoch_end_callback=selection)
        finally:
            selection.close()
        metrics = selection.metrics
        verification = selection.verify(model_args)
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        write_json(run / "summary.json", summary)
        LOG_ERROR("Training failed: %s", summary["error"])
        raise
    summary.update(completed=True, epochs=metrics, **verification)
    write_json(run / "summary.json", summary)
    LOG_INFO("Completed: %s", run)


if __name__ == "__main__":
    main()
