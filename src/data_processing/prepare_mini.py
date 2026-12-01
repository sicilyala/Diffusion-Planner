"""Usage: python -m src.data_processing.prepare_mini --work_space . --data_path data/nuPlan/v1.1_mini --map_path data/nuPlan/maps --output_path output/data_processing/prepare_mini/example --seed 3407

Outputs: samples, three split lists, scene records, args.json and summary.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import json
import math
from pathlib import Path
import random
import sqlite3
from typing import Any, Iterator
from unittest.mock import patch

from src.common.json_io import write_json
from src.common.logger_setup import (
    LOG_DEBUG,
    LOG_ERROR,
    LOG_INFO,
    LOG_WARNING,
    setup_logger,
)
from src.data_processing.mini_dataset import SPLITS, check_npz

LOGGER = setup_logger(__name__)
CONNECT = sqlite3.connect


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


def prepare(
    scenes: list[dict[str, Any]],
    data_path: Path,
    run: Path,
    config: dict[str, Any],
    features: argparse.Namespace,
) -> dict[str, list[str]]:
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import (
        NuPlanScenario,
    )
    from diffusion_planner.data_process.data_processor import DataProcessor

    cache = run / "samples"
    cache.mkdir()
    from copy import copy

    processor_args = copy(features)
    processor_args.save_path = str(cache)
    processor = DataProcessor(processor_args)
    names: dict[str, list[str]] = {split: [] for split in SPLITS}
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
            check_npz(cache / name, vars(features))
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
                "Processed scene %d/%d; usable train/validation/test samples %d",
                index + 1,
                len(scenes),
                sum(map(len, names.values())),
            )
    return names


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a reusable nuPlan mini dataset"
    )
    for name in ("work_space", "data_path", "map_path", "output_path"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    return args


def main() -> None:
    args = get_args()
    root = Path(args.work_space).resolve()
    data_path = (root / args.data_path).resolve()
    map_path = (root / args.map_path).resolve()
    run = (root / args.output_path).resolve()
    if (
        not run.is_relative_to(root)
        or run.is_relative_to(root / "data")
        or any(run.is_relative_to(source) for source in (data_path, map_path))
    ):
        raise ValueError("Output must be inside repository and outside source data")
    if not run.is_dir():
        raise ValueError("Run directory must be created by the Shell launcher")
    summary: dict[str, Any] = dict(completed=False)
    scenes: list[dict[str, Any]] = []
    names: dict[str, list[str]] = {split: [] for split in SPLITS}
    write_json(run / "summary.json", summary)
    try:
        config = json.loads(
            (root / "config/data_processing/prepare_mini.json").read_text()
        )
        # DataProcessor supports these fixed horizons, at 10 Hz.
        if (config["past_seconds"], config["future_seconds"]) != (2, 8):
            raise ValueError("Mini preprocessing requires 2 s history and 8 s future")
        if (config["features"]["time_len"], config["features"]["future_len"]) != (
            21,
            80,
        ):
            raise ValueError(
                "Mini preprocessing requires 21 history and 80 future states"
            )
        ratios = config["split_ratios"]
        if (
            len(ratios) != 3
            or any(r <= 0 for r in ratios)
            or not math.isclose(sum(ratios), 1)
        ):
            raise ValueError("Three positive split ratios must sum to one")
        write_json(run / "args.json", dict(vars(args), configuration=config))
        LOG_INFO("Dataset directory: %s", run)
        scenes = select_scenes(data_path, args.seed, ratios)
        mirror_maps(map_path, run / "maps", config["map_version"])
        names = prepare(
            scenes, data_path, run, config, argparse.Namespace(**config["features"])
        )
        summary.update(
            scene_count=len(scenes),
            splits=dict(Counter(scene["split"] for scene in scenes)),
            statuses=dict(Counter(scene["status"] for scene in scenes)),
            **{f"{split}_samples": len(names[split]) for split in SPLITS},
        )
        if any(not names[split] for split in SPLITS):
            raise ValueError("Each split must contain at least one usable sample")
        summary["completed"] = True
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        LOG_ERROR("Preprocessing failed: %s", summary["error"])
        raise
    finally:
        for split in SPLITS:
            write_json(
                run / f"{split}_scenes.json", [s for s in scenes if s["split"] == split]
            )
            write_json(run / f"{split}_files.json", names[split])
        write_json(run / "summary.json", summary)
    LOG_INFO("Completed dataset: %s", run)


if __name__ == "__main__":
    main()
