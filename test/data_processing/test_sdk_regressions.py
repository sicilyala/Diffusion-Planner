"""Regression coverage for read-only SDK preprocessing."""

from argparse import Namespace
import json
from pathlib import Path
import sqlite3
import warnings

import geopandas as gpd
import numpy as np
import pytest

from src.data_processing.prepare_mini import (
    mirror_maps,
    prepare,
    readonly_sdk,
    select_scenes,
)


@pytest.mark.parametrize("raise_inside", [False, True])
def test_sdk_null_map_ids_and_restoration(raise_inside):
    from nuplan.common.maps.nuplan_map import (
        lane,
        roadblock,
        roadblock_connector,
        utils,
    )
    from nuplan.database.nuplan_db.lidar_pc import LidarPc

    modules = (utils, lane, roadblock, roadblock_connector)
    originals = [module.get_all_rows_with_value for module in modules]
    converter = LidarPc.__dict__["from_db_row"]
    connect = sqlite3.connect
    elements = gpd.GeoDataFrame(
        {"lane_fid": [7.0, np.nan, 8.0, 7.0]}, index=[5, 2, 9, 1]
    )
    before = elements.copy(deep=True)
    try:
        with readonly_sdk(), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for module in modules:
                result = module.get_all_rows_with_value(elements, "lane_fid", "7")
                assert result.index.tolist() == [5, 1]
                assert module.get_all_rows_with_value(elements, "lane_fid", "99").empty
                assert module.get_all_rows_with_value(
                    elements.iloc[[1]], "lane_fid", "7"
                ).empty
            assert utils.get_row_with_value(elements, "lane_fid", "8")["lane_fid"] == 8
            if raise_inside:
                raise ValueError("probe")
    except ValueError as error:
        assert raise_inside and str(error) == "probe"
    assert [module.get_all_rows_with_value for module in modules] == originals
    assert LidarPc.__dict__["from_db_row"] is converter
    assert sqlite3.connect is connect
    assert elements.equals(before)


@pytest.mark.parametrize(
    "previous,following", [(None, b"\x02"), (b"\x00", None), (b"\x00", b"\x02")]
)
def test_sdk_nullable_lidar_links(previous, following):
    from nuplan.database.nuplan_db.lidar_pc import LidarPc

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT ? AS token, ? AS prev_token, ? AS next_token",
            (b"\x01", previous, following),
        ).fetchone()
        with readonly_sdk():
            result = LidarPc.from_db_row(row)
        assert result.token == "01"
        assert result.prev_token == (previous.hex() if previous is not None else None)
        assert result.next_token == (following.hex() if following is not None else None)
        assert result.ego_pose_token is None
    finally:
        connection.close()


def test_real_problem_scenes_prepare_without_runtime_warnings(tmp_path):
    root = Path(__file__).resolve().parents[2]
    data = root / "data/nuPlan/v1.1_mini"
    if not data.exists():
        pytest.skip("Local mini data unavailable")
    tokens = {"de4e839f96b85b95", "86225843956b5887", "900c6446007855de"}
    scenes = [
        s
        for s in select_scenes(data, 3407, [0.7, 0.15, 0.15])
        if s["scene_token"] in tokens
    ]
    assert len(scenes) == 3
    config = json.loads((root / "config/data_processing/prepare_mini.json").read_text())
    mirror_maps(root / "data/nuPlan/maps", tmp_path / "maps", config["map_version"])
    features = Namespace(**config["features"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        names = prepare(scenes, data, tmp_path, config, features)
    assert all(s["status"] == "prepared" for s in scenes), scenes
    assert sum(map(len, names.values())) == 3
    assert len(list((tmp_path / "samples").glob("*.npz"))) == 3
