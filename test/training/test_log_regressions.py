"""Training scheduler and logger regressions."""

from argparse import Namespace
from copy import deepcopy
from unittest.mock import Mock
import warnings

import pytest
import torch
from torch.optim.lr_scheduler import LinearLR, MultiplicativeLR, SequentialLR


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
