"""Read-only interface for prepared mini datasets; no training or SDK imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")


def check_npz(path: Path, features: dict[str, int]) -> None:
    import numpy as np

    shapes = {
        "ego_current_state": (10,),
        "ego_agent_future": (features["future_len"], 3),
        "neighbor_agents_past": (
            features["agent_num"],
            features["time_len"],
            features["agent_state_dim"],
        ),
        "neighbor_agents_future": (features["agent_num"], features["future_len"], 3),
        "static_objects": (
            features["static_objects_num"],
            features["static_objects_state_dim"],
        ),
        "lanes": (
            features["lane_num"],
            features["lane_len"],
            features["lane_state_dim"],
        ),
        "route_lanes": (
            features["route_num"],
            features["route_len"],
            features["route_state_dim"],
        ),
        "lanes_speed_limit": (features["lane_num"], 1),
        "lanes_has_speed_limit": (features["lane_num"], 1),
        "route_lanes_speed_limit": (features["route_num"], 1),
        "route_lanes_has_speed_limit": (features["route_num"], 1),
    }
    with np.load(path, allow_pickle=False) as data:
        for key, shape in shapes.items():
            if key not in data:
                raise ValueError(f"Missing {key} in {path}")
            if data[key].shape != shape:
                raise ValueError(
                    f"Invalid {key} in {path}: expected {shape}, got {data[key].shape}"
                )
            if not np.isfinite(data[key]).all():
                raise ValueError(f"Nonfinite {key} in {path}")


def read_dataset(
    dataset_path: Path, expected_features: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Validate the completed artifact before training; never repair its files."""
    summary = json.loads((dataset_path / "summary.json").read_text())
    if summary.get("completed") is not True:
        raise ValueError("Dataset is incomplete; run prepare_mini first")
    metadata = json.loads((dataset_path / "args.json").read_text())
    features = metadata.get("configuration", {}).get("features")
    if not isinstance(features, dict):
        raise ValueError("Dataset has no feature metadata; run prepare_mini first")
    for name, value in features.items():
        if expected_features.get(name) != value:
            raise ValueError(f"Incompatible dataset feature {name}: {value}")
    # Require the complete feature contract, including keys used by NPZ checks.
    feature_fields = set(
        (
            "future_len",
            "time_len",
            "agent_num",
            "agent_state_dim",
            "static_objects_num",
            "static_objects_state_dim",
            "lane_num",
            "lane_len",
            "lane_state_dim",
            "route_num",
            "route_len",
            "route_state_dim",
        )
    )
    if set(features) != feature_fields:
        raise ValueError("Incomplete dataset feature metadata")
    names: dict[str, list[str]] = {}
    seen_samples: set[str] = set()
    seen_scenes: set[tuple[str, str]] = set()
    for split in SPLITS:
        files = json.loads((dataset_path / f"{split}_files.json").read_text())
        if not files or summary.get(f"{split}_samples") != len(files):
            raise ValueError(f"Missing or inconsistent {split} samples")
        scenes = json.loads((dataset_path / f"{split}_scenes.json").read_text())
        prepared = {s["sample"] for s in scenes if s["status"] == "prepared"}
        if prepared != set(files):
            raise ValueError(f"Inconsistent {split} scene and file lists")
        for scene in scenes:
            identity = (scene["database"], scene["scene_token"])
            if identity in seen_scenes:
                raise ValueError("Duplicate scene across dataset splits")
            seen_scenes.add(identity)
        for name in files:
            if Path(name).name != name or name in seen_samples:
                raise ValueError(f"Invalid or duplicate sample: {name}")
            seen_samples.add(name)
            check_npz(dataset_path / "samples" / name, features)
        names[split] = files
    return metadata, names
