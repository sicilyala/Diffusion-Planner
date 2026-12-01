"""Exercise dataset reuse and the train/verify/test sequence without a GPU."""

from argparse import Namespace
import json
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest
import torch

from src.training import mini_polit as entry


@pytest.mark.parametrize("test_fails", [False, True])
@pytest.mark.parametrize("stopped_early", [False, True])
def test_training_reuses_dataset_and_completes_only_after_test(
    prepared_dataset, tmp_path, monkeypatch, test_fails, stopped_early
):
    from src.training import train_predictor, validation

    dataset, features = prepared_dataset
    before = {
        p.relative_to(dataset): p.read_bytes()
        for p in dataset.rglob("*")
        if p.is_file()
    }
    root = tmp_path / "workspace"
    config = root / "config/training/mini_polit.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "config/training/mini_polit.json", config
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    ones = torch.ones
    monkeypatch.setattr(torch, "ones", lambda *args, **kwargs: ones(*args))
    for key in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
    events = []

    class Selection:
        patience = 10

        def __init__(self, run, args, *, dataset_path):
            assert dataset_path == dataset
            self.stopped_early = stopped_early
            count = 11 if stopped_early else 12
            self.metrics = [dict(epoch=epoch + 1) for epoch in range(count)]

        def verify(self, args):
            events.append((args.seed, "verify"))
            return dict(best_epoch=1, checkpoint_reloaded=True)

        def test(self, args):
            events.append((args.seed, "test"))
            if test_fails:
                raise ValueError("Test evaluation failed")
            return dict(ade=1.0, fde=2.0, samples=1)

        def close(self):
            events.append((None, "close"))

    monkeypatch.setattr(validation, "BestValidation", Selection)
    monkeypatch.setattr(
        train_predictor,
        "model_training",
        lambda args, **kwargs: events.append((args.seed, "train")),
    )
    monkeypatch.setattr(
        entry,
        "model_arguments",
        lambda args, run, config: Namespace(**features, seed=args.seed),
    )
    for seed in (12, 99):
        run = root / f"output/run_{seed}"
        run.mkdir(parents=True)
        args = Namespace(
            work_space=str(root),
            dataset_path=str(dataset),
            output_path=str(run),
            seed=seed,
            batch_size=1,
            train_epochs=12,
            learning_rate=1e-4,
            num_workers=0,
            gpu_id=0,
        )
        monkeypatch.setattr(entry, "get_args", lambda: args)
        if test_fails:
            with pytest.raises(ValueError, match="Test evaluation failed"):
                entry.main()
        else:
            entry.main()
        summary = json.loads((run / "summary.json").read_text())
        assert summary["completed"] is not test_fails
        assert summary["best_epoch"] == 1
        assert summary["test_samples"] == 1
        assert ("test" in summary) is not test_fails
        assert summary["epochs_completed"] == (11 if stopped_early else 12)
        assert summary["stopped_early"] is stopped_early
        assert summary["early_stop_patience"] == 10
        assert summary["stop_reason"] == (
            "early_stopping" if stopped_early else "max_epochs"
        )
    assert events == [
        (12, "train"),
        (12, "verify"),
        (12, "test"),
        (None, "close"),
        (99, "train"),
        (99, "verify"),
        (99, "test"),
        (None, "close"),
    ]
    assert before == {
        p.relative_to(dataset): p.read_bytes()
        for p in dataset.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize("problem", ["incomplete", "small_batch"])
def test_invalid_dataset_never_starts_training(
    prepared_dataset, tmp_path, monkeypatch, problem
):
    from src.common.json_io import write_json

    dataset, features = prepared_dataset
    if problem == "incomplete":
        write_json(dataset / "summary.json", dict(completed=False))
    root = tmp_path / "workspace"
    config = root / "config/training/mini_polit.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"normalization_file": "config/normalization.json"}')
    run = root / "output/run"
    run.mkdir(parents=True)
    monkeypatch.setattr(
        entry,
        "get_args",
        lambda: Namespace(
            work_space=str(root),
            dataset_path=str(dataset),
            output_path=str(run),
            batch_size=8,
        ),
    )
    monkeypatch.setattr(entry, "model_arguments", lambda *args: Namespace(**features))
    check_cuda = Mock(side_effect=AssertionError("GPU must not be used"))
    monkeypatch.setattr(torch.cuda, "is_available", check_cuda)
    with pytest.raises(ValueError, match="incomplete|batch"):
        entry.main()
    check_cuda.assert_not_called()
    assert json.loads((run / "summary.json").read_text())["completed"] is False
