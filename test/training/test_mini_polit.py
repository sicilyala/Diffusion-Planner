"""Training model and logger regression tests."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("epochs", [None, 17])
def test_mini_epoch_default_and_override(monkeypatch, epochs):
    from src.training.mini_polit import get_args

    argv = [
        "mini_polit",
        "--work_space",
        ".",
        "--dataset_path",
        "dataset",
        "--output_path",
        "output/run",
    ]
    if epochs is not None:
        argv.extend(["--train_epochs", str(epochs)])
    monkeypatch.setattr("sys.argv", argv)
    assert get_args().train_epochs == (200 if epochs is None else epochs)


def test_model_arguments_use_prepared_inputs_and_separate_run(
    prepared_dataset, tmp_path
):
    from argparse import Namespace
    from src.training.mini_polit import model_arguments
    from src.data_processing.mini_dataset import read_dataset

    dataset, _ = prepared_dataset
    root = Path(__file__).resolve().parents[2]
    args = Namespace(
        work_space=str(root),
        dataset_path=str(dataset),
        seed=99,
        batch_size=8,
        train_epochs=5,
        learning_rate=1e-4,
        num_workers=0,
    )
    run = tmp_path / "run"
    model_args = model_arguments(
        args, run, dict(normalization_file="config/normalization.json")
    )
    assert model_args.train_set == str(dataset / "samples")
    assert model_args.train_set_list == str(dataset / "train_files.json")
    assert model_args.save_dir == str(run)
    assert model_args.seed == 99
    assert model_args.train_epochs == 5
    assert model_args.warm_up_epoch == 2
    assert read_dataset(dataset, vars(model_args))[0]["seed"] == 3407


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
