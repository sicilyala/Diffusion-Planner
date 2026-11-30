"""Regression coverage for warnings and skipped scenes in mini training."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from unittest.mock import Mock
import warnings

import geopandas as gpd
import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import LinearLR, MultiplicativeLR, SequentialLR

from src.training.mini_polit import (
    mirror_maps,
    model_arguments,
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


def original_scheduler(optimizer, warmup):
    return SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=0.1, total_iters=warmup - 1),
            MultiplicativeLR(optimizer, lr_lambda=lambda epoch: 1.0),
        ],
        milestones=[warmup],
    )


@pytest.mark.parametrize("warmup", [2, 5])
def test_scheduler_matches_original_and_loads_old_state(warmup):
    from diffusion_planner.utils.lr_schedule import CosineAnnealingWarmUpRestarts

    def optimizer():
        return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)

    old_opt, new_opt = optimizer(), optimizer()
    old = original_scheduler(old_opt, warmup)
    new = CosineAnnealingWarmUpRestarts(new_opt, 10, warmup)
    for epoch in range(10):
        assert new.get_last_lr() == pytest.approx(old.get_last_lr())
        if epoch in (warmup - 1, warmup, warmup + 1):
            restored_opt = optimizer()
            restored = CosineAnnealingWarmUpRestarts(restored_opt, 10, warmup)
            restored_opt.load_state_dict(deepcopy(old_opt.state_dict()))
            restored.load_state_dict(deepcopy(old.state_dict()))
            assert restored.state_dict().keys() == old.state_dict().keys()
            restored_opt.step()
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                restored.step()
            # Compare the next rate without advancing the reference scheduler.
            assert restored_opt.param_groups[0]["lr"] == pytest.approx(1e-4)
        old_opt.step()
        new_opt.step()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            old.step()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            new.step()


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("resume_id", [None, "saved-id"])
def test_logger_resume_matches_mode(monkeypatch, tmp_path, online, resume_id):
    from diffusion_planner.utils import tb_log

    initialize = Mock(return_value=Namespace(id="run-id"))
    monkeypatch.setattr(tb_log.wandb, "init", initialize)
    monkeypatch.setattr(tb_log.wandb, "config", Mock())
    monkeypatch.setattr(tb_log, "SummaryWriter", Mock())
    monkeypatch.setenv("WANDB_MODE", "offline")
    logger = tb_log.TensorBoardLogger(
        "test", "", Namespace(use_wandb=online), resume_id, str(tmp_path)
    )
    options = initialize.call_args.kwargs
    assert options.get("resume") == ("allow" if online else None)
    assert options["id"] == resume_id
    logger.log_metrics({"loss": 1.0}, 1)
    logger.writer.add_scalar.assert_called_once_with("loss", 1.0, 1)
    logger.finish()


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
    config = json.loads((root / "config/training/mini_polit.json").read_text())
    mirror_maps(root / "data/nuPlan/maps", tmp_path / "maps", config["map_version"])
    args = Namespace(
        work_space=str(root),
        batch_size=8,
        train_epochs=5,
        learning_rate=1e-4,
        num_workers=0,
        seed=3407,
    )
    model_args = model_arguments(args, tmp_path, config)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        names = prepare(scenes, data, tmp_path, config, model_args)
    assert all(s["status"] == "prepared" for s in scenes), scenes
    assert sum(map(len, names.values())) == 3
    assert len(list((tmp_path / "samples").glob("*.npz"))) == 3
