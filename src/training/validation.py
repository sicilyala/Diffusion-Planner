"""Validation and best-checkpoint selection for the mini workflow."""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusion_planner.utils.dataset import DiffusionPlannerData
from diffusion_planner.utils.train_utils import save_model
from src.common.logger_setup import (
    LOG_DEBUG,
    LOG_ERROR,
    LOG_INFO,
    LOG_WARNING,
    setup_logger,
)

LOGGER = setup_logger(__name__)


def displacement_errors(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    distances = torch.linalg.vector_norm(prediction[..., :2] - target[..., :2], dim=-1)
    return distances.mean(dim=-1), distances[..., -1]


def evaluate(model: Any, loader: Any, args: Any, seed: int) -> dict[str, Any]:
    """Evaluate ego trajectories without changing training RNG states or model mode."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    device = torch.device(args.device)
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    ade_sum = fde_sum = 0.0
    count = 0
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model.eval()
            for batch in loader:
                inputs = {
                    key: batch[index].to(device)
                    for key, index in (
                        ("ego_current_state", 0),
                        ("neighbor_agents_past", 2),
                        ("lanes", 4),
                        ("lanes_speed_limit", 5),
                        ("lanes_has_speed_limit", 6),
                        ("route_lanes", 7),
                        ("route_lanes_speed_limit", 8),
                        ("route_lanes_has_speed_limit", 9),
                        ("static_objects", 10),
                    )
                }
                _, output = model(args.observation_normalizer(inputs))
                ade, fde = displacement_errors(
                    output["prediction"][:, 0], batch[1].to(device)
                )
                if not torch.isfinite(ade).all() or not torch.isfinite(fde).all():
                    raise ValueError("Nonfinite validation error")
                ade_sum += ade.double().sum().item()
                fde_sum += fde.double().sum().item()
                count += ade.numel()
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, mode in modes:
            module.training = mode
    if count == 0:
        raise ValueError("No validation samples")
    LOG_DEBUG("Validated %d windows", count)
    return dict(ade=ade_sum / count, fde=fde_sum / count, samples=count)


class BestValidation:
    """Single callback for model_training; owns validation and one checkpoint."""

    def __init__(self, run: Path, args: Any):
        self.run, self.seed = run, args.seed + 2
        dataset = DiffusionPlannerData(
            str(run / "samples"),
            str(run / "validation_files.json"),
            args.agent_num,
            args.predicted_neighbor_num,
            args.future_len,
        )
        if not len(dataset):
            raise ValueError("No usable validation windows")
        self.loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        (run / "checkpoints").mkdir()
        self.metrics: list[dict[str, Any]] = []
        self.best: dict[str, Any] | None = None
        self.logger: Any = None

    def __call__(
        self,
        *,
        epoch: int,
        model: Any,
        ema: Any,
        optimizer: Any,
        scheduler: Any,
        logger: Any,
        losses: dict[str, Any],
        args: Any,
    ) -> None:
        from src.training.mini_polit import write_json

        self.logger = logger

        if not all(math.isfinite(float(value)) for value in losses.values()):
            LOG_ERROR("Nonfinite training loss at epoch %d", epoch + 1)
            raise ValueError("Nonfinite training loss")
        validation = evaluate(ema.ema, self.loader, args, self.seed)
        entry = dict(
            epoch=epoch + 1,
            learning_rate=optimizer.param_groups[0]["lr"],
            train_losses=losses,
            validation=validation,
        )
        self.metrics.append(entry)
        if self.best is None or validation["ade"] < self.best["validation"]["ade"]:
            save_model(
                model,
                optimizer,
                scheduler,
                str(self.run / "checkpoints"),
                epoch,
                losses["loss"],
                logger.id,
                ema.ema,
                filename="best.pth",
            )
            self.best = entry
            write_json(
                self.run / "best.json",
                dict(
                    entry,
                    criterion="EMA ego ADE",
                    units="meters",
                    validation_seed=self.seed,
                ),
            )
        logger.log_metrics(
            {f"validation/{key}": validation[key] for key in ("ade", "fde")}, epoch + 1
        )
        write_json(self.run / "metrics.json", self.metrics)
        LOG_INFO(
            "Epoch %d validation: ADE %.6f m, FDE %.6f m; best epoch %d",
            epoch + 1,
            validation["ade"],
            validation["fde"],
            self.best["epoch"],
        )

    def close(self) -> None:
        import wandb

        if self.logger is not None:
            self.logger.finish()
        if wandb.run is not None:
            wandb.finish()

    def verify(self, args: Any) -> dict[str, Any]:
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner

        checkpoint = torch.load(
            self.run / "checkpoints/best.pth", map_location="cpu", weights_only=False
        )
        for key in ("model", "ema_state_dict"):
            if not all(
                torch.isfinite(value).all() for value in checkpoint[key].values()
            ):
                raise ValueError("Nonfinite checkpoint weights")
        model = Diffusion_Planner(args).to(args.device)
        model.load_state_dict(checkpoint["ema_state_dict"])
        result = evaluate(model, self.loader, args, self.seed)
        assert self.best is not None
        for key in ("ade", "fde"):
            if not math.isclose(
                result[key], self.best["validation"][key], rel_tol=1e-6, abs_tol=1e-6
            ):
                LOG_WARNING("Recomputed %s differs from selected checkpoint", key)
                raise ValueError("Best checkpoint validation mismatch")
        if list((self.run / "checkpoints").iterdir()) != [
            self.run / "checkpoints/best.pth"
        ]:
            raise ValueError("Expected exactly one checkpoint")
        return dict(
            checkpoint_reloaded=True,
            validation_recomputed=result,
            best_epoch=checkpoint["epoch"],
        )
