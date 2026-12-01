import json
from pathlib import Path
import sqlite3
from argparse import Namespace
import shutil

import pytest

from src.data_processing.prepare_mini import (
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


@pytest.mark.parametrize("empty_test", [False, True])
def test_preprocessing_runs_without_cuda_and_records_completion(
    prepared_dataset, tmp_path, monkeypatch, empty_test
):
    from src.data_processing import prepare_mini as entry
    import torch

    dataset, _ = prepared_dataset
    root = tmp_path / "workspace"
    config_path = root / "config/data_processing/prepare_mini.json"
    config_path.parent.mkdir(parents=True)
    shutil.copyfile(
        Path(__file__).resolve().parents[2]
        / "config/data_processing/prepare_mini.json",
        config_path,
    )
    run = root / "output/prepared"
    run.mkdir(parents=True)
    args = Namespace(
        work_space=str(root),
        data_path="raw",
        map_path="maps",
        output_path=str(run),
        seed=12,
    )
    monkeypatch.setattr(entry, "get_args", lambda: args)
    scenes = [
        json.loads((dataset / f"{split}_scenes.json").read_text())[0]
        for split in ("train", "validation", "test")
    ]
    monkeypatch.setattr(entry, "select_scenes", lambda data, seed, ratios: scenes)
    monkeypatch.setattr(entry, "mirror_maps", lambda *args: None)

    def prepare(*args):
        shutil.copytree(dataset / "samples", run / "samples")
        return {
            split: ([] if empty_test and split == "test" else [f"{split}.npz"])
            for split in ("train", "validation", "test")
        }

    monkeypatch.setattr(entry, "prepare", prepare)
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: pytest.fail("Preprocessing must not check CUDA"),
    )
    if empty_test:
        with pytest.raises(ValueError, match="Each split"):
            entry.main()
    else:
        entry.main()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["completed"] is not empty_test
    assert summary["test_samples"] == (0 if empty_test else 1)
    assert (run / "test_files.json").exists()
    assert json.loads((run / "args.json").read_text())["seed"] == 12
