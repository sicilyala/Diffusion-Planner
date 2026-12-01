"""Small prepared artifacts shared by workflow integration tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.common.json_io import write_json


@pytest.fixture
def prepared_dataset(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/data_processing/prepare_mini.json").read_text())
    dataset = tmp_path / "dataset"
    (dataset / "samples").mkdir(parents=True)
    arrays = {
        "ego_current_state": np.zeros(10, dtype=np.float32),
        "ego_agent_future": np.zeros((80, 3), dtype=np.float32),
        "neighbor_agents_past": np.zeros((32, 21, 11), dtype=np.float32),
        "neighbor_agents_future": np.zeros((32, 80, 3), dtype=np.float32),
        "static_objects": np.zeros((5, 10), dtype=np.float32),
        "lanes": np.zeros((70, 20, 12), dtype=np.float32),
        "route_lanes": np.zeros((25, 20, 12), dtype=np.float32),
        "lanes_speed_limit": np.zeros((70, 1), dtype=np.float32),
        "lanes_has_speed_limit": np.zeros((70, 1), dtype=bool),
        "route_lanes_speed_limit": np.zeros((25, 1), dtype=np.float32),
        "route_lanes_has_speed_limit": np.zeros((25, 1), dtype=bool),
    }
    write_json(dataset / "args.json", dict(seed=3407, configuration=config))
    write_json(
        dataset / "summary.json",
        dict(completed=True, train_samples=1, validation_samples=1, test_samples=1),
    )
    for split in ("train", "validation", "test"):
        name = f"{split}.npz"
        np.savez(dataset / "samples" / name, **arrays)
        write_json(dataset / f"{split}_files.json", [name])
        write_json(
            dataset / f"{split}_scenes.json",
            [
                dict(
                    database="sample.db",
                    scene_token=split,
                    split=split,
                    status="prepared",
                    sample=name,
                )
            ],
        )
    return dataset, config["features"]
