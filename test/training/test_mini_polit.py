import json
from pathlib import Path
import sqlite3

import pytest

from src.training.mini_polit import (
    mirror_maps,
    read_connection,
    readonly_sdk,
    select_scenes,
)


def make_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript("""CREATE TABLE log(token BLOB, location TEXT);
        CREATE TABLE scene(token BLOB, log_token BLOB);
        CREATE TABLE lidar_pc(token BLOB, scene_token BLOB, timestamp INTEGER);
        INSERT INTO log VALUES (X'01', 'las_vegas');""")
    for scene in range(20):
        token = scene.to_bytes(2, "big")
        connection.execute("INSERT INTO scene VALUES (?, ?)", (token, b"\x01"))
        for frame in range(401 if scene else 10):
            connection.execute(
                "INSERT INTO lidar_pc VALUES (?, ?, ?)",
                (
                    (scene * 1000 + frame).to_bytes(4, "big"),
                    token,
                    scene * 30_000_000 + frame * 50_000,
                ),
            )
    connection.commit()
    connection.close()


def test_splits_are_disjoint_reproducible_and_windows_stay_inside_scene(tmp_path):
    make_database(tmp_path / "sample.db")
    scenes = select_scenes(tmp_path, 3407, [0.7, 0.15, 0.15])
    assert scenes == select_scenes(tmp_path, 3407, [0.7, 0.15, 0.15])
    sets = [
        {s["scene_token"] for s in scenes if s["split"] == split}
        for split in ("train", "validation", "test")
    ]
    assert list(map(len, sets)) == [14, 3, 3]
    assert len(set.union(*sets)) == 20
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(s["window"] is None for s in scenes) == 1
    for scene in scenes:
        if scene["window"]:
            assert scene["scene_start_us"] <= scene["window"]["start_us"]
            assert scene["window"]["end_us"] <= scene["scene_end_us"]


def test_connections_reject_writes_including_sdk(tmp_path):
    path = tmp_path / "sample.db"
    make_database(path)
    connection = read_connection(path)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM scene")
    connection.close()
    with readonly_sdk():
        connection = sqlite3.connect(str(path))
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("DELETE FROM scene")
        connection.close()
    assert len(select_scenes(tmp_path, 3407, [0.7, 0.15, 0.15])) == 20


def test_map_reference_directory_keeps_locks_outside_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "city" / "v1").mkdir(parents=True)
    (source / "city" / "v1" / "map.gpkg").write_bytes(b"map")
    (source / "maps.json").write_text(json.dumps({"city": {"version": "v1"}}))
    target = tmp_path / "references"
    mirror_maps(source, target, "maps")
    (target / ".maplocks").mkdir()
    assert (target / "city/v1/map.gpkg").read_bytes() == b"map"
    assert not (source / ".maplocks").exists()


def test_real_mini_allocation_and_reproducibility():
    data_path = Path(__file__).resolve().parents[2] / "data/nuPlan/v1.1_mini"
    if not data_path.exists():
        pytest.skip("Local mini data unavailable")
    first = select_scenes(data_path, 3407, [0.7, 0.15, 0.15])
    assert len(first) == 1364
    assert [
        sum(s["split"] == split for s in first)
        for split in ("train", "validation", "test")
    ] == [954, 205, 205]
    assert len({(s["database"], s["scene_token"]) for s in first}) == 1364
    assert first == select_scenes(data_path, 3407, [0.7, 0.15, 0.15])


def test_training_defaults_construct_model_without_guidance():
    from src.training.train_predictor import get_args
    from diffusion_planner.model.diffusion_planner import Diffusion_Planner

    root = Path(__file__).resolve().parents[2]
    args = get_args(
        [
            "--device",
            "cpu",
            "--normalization_file_path",
            str(root / "config/normalization.json"),
        ]
    )
    model = Diffusion_Planner(args)
    assert model.decoder.decoder._guidance_fn is None


def test_original_tensorboard_offline_wandb(tmp_path, monkeypatch):
    from argparse import Namespace
    from unittest.mock import Mock

    import wandb
    from diffusion_planner.utils.tb_log import TensorBoardLogger

    for name in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR"):
        monkeypatch.setenv(name, str(tmp_path / name))

    termwarn = Mock(wraps=wandb.termwarn)
    monkeypatch.setattr(wandb, "termwarn", termwarn)

    logger = TensorBoardLogger(
        "test", "", Namespace(use_wandb=False), None, str(tmp_path)
    )
    logger.log_metrics({"loss": 1.0}, 1)
    logger.finish()
    assert wandb.run.settings.mode == "offline"
    wandb.finish()
    assert not any(
        "`resume` will be ignored" in str(call) for call in termwarn.call_args_list
    )
    assert list((tmp_path / "tb").glob("events.out.tfevents.*"))
