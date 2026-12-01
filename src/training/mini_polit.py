"""Usage: python -m src.training.mini_polit --work_space . --dataset_path output/data_processing/prepare_mini/example --output_path output/training/mini_polit/example

Outputs: training logs, validation metrics, best checkpoint and test metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from src.common.json_io import write_json
from src.common.logger_setup import (
    LOG_ERROR,
    LOG_INFO,
    LOG_WARNING,  # noqa: F401 - shared logging contract
    setup_logger,
)
from src.data_processing.mini_dataset import SPLITS, read_dataset

LOGGER = setup_logger(__name__)


def model_arguments(args: argparse.Namespace, run: Path, config: dict[str, Any]) -> argparse.Namespace:
    from src.training.train_predictor import get_args as training_args

    return training_args(
        [
            "--train_set",
            str(Path(args.dataset_path) / "samples"),
            "--train_set_list",
            str(Path(args.dataset_path) / "train_files.json"),
            "--save_dir",
            str(run),
            "--name",
            "mini_polit",
            "--normalization_file_path",
            str(Path(args.work_space) / config["normalization_file"]),
            "--ddp",
            "false",
            "--batch_size",
            str(args.batch_size),
            "--train_epochs",
            str(args.train_epochs),
            "--learning_rate",
            str(args.learning_rate),
            "--num_workers",
            str(args.num_workers),
            "--warm_up_epoch",
            "2",
            "--seed",
            str(args.seed),
        ]
    )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, validate and test a prepared mini dataset")
    for name in ("work_space", "dataset_path", "output_path"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--train_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()
    if args.train_epochs < 2 or args.batch_size < 1 or min(args.num_workers, args.seed, args.gpu_id) < 0:
        parser.error("Invalid integer option")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    return args


def main() -> None:
    args = get_args()
    root = Path(args.work_space).resolve()
    dataset_path = (root / args.dataset_path).resolve()
    args.dataset_path = str(dataset_path)
    run = (root / args.output_path).resolve()
    if not run.is_relative_to(root) or run.is_relative_to(root / "data") or run.is_relative_to(dataset_path):
        raise ValueError("Output must be inside repository and outside source data and dataset")
    if not run.is_dir():
        raise ValueError("Run directory must be created by the Shell launcher")
    summary: dict[str, Any] = dict(completed=False, dataset_path=str(dataset_path))
    write_json(run / "summary.json", summary)
    try:
        config = json.loads((root / "config/training/mini_polit.json").read_text())
        model_args = model_arguments(args, run, config)
        metadata, names = read_dataset(dataset_path, vars(model_args))
        summary.update(**{f"{split}_samples": len(names[split]) for split in SPLITS})
        if len(names["train"]) < args.batch_size:
            raise ValueError("Train samples must fill at least one batch")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; run on hkpc with GPU device access")
        (torch.ones(2, device="cuda") * 2).sum().item()
        for key, folder in (
            ("WANDB_CACHE_DIR", "wandb_cache"),
            ("WANDB_CONFIG_DIR", "wandb_config"),
            ("WANDB_DATA_DIR", "wandb_data"),
        ):
            os.environ[key] = str(run / folder)
        write_json(
            run / "args.json",
            dict(
                vars(args),
                configuration=config,
                dataset_configuration=metadata,
                device=torch.cuda.get_device_name(0),
            ),
        )
        LOG_INFO("Run directory: %s; dataset: %s", run, dataset_path)
        from src.training.train_predictor import model_training
        from src.training.validation import BestValidation

        selection = BestValidation(run, model_args, dataset_path=dataset_path)
        try:
            model_training(model_args, epoch_end_callback=selection)
            summary.update(
                epochs=selection.metrics,
                epochs_completed=len(selection.metrics),
                stopped_early=selection.stopped_early,
                stop_reason=("early_stopping" if selection.stopped_early else "max_epochs"),
                early_stop_patience=selection.patience,
            )
            verification = selection.verify(model_args)
            summary.update(**verification)
            write_json(run / "summary.json", summary)
            summary["test"] = selection.test(model_args)
        finally:
            selection.close()
        summary["completed"] = True
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        LOG_ERROR("Mini Pilot failed: %s", summary["error"])
        raise
    finally:
        write_json(run / "summary.json", summary)
    LOG_INFO("Completed: %s", run)


if __name__ == "__main__":
    main()
