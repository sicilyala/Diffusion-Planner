"""Exercise joint metric patience and the training loop with controlled scores."""

from argparse import Namespace
import json
from unittest.mock import Mock

import pytest
import torch

from src.training import validation


@pytest.fixture
def validation_epochs(tmp_path, monkeypatch):
    args = Namespace(seed=12, train_epochs=200)
    monkeypatch.setattr(validation, "evaluation_loader", lambda *a: [])
    selector = validation.BestValidation(tmp_path, args, dataset_path=tmp_path)
    evaluation = Mock()
    saved = Mock()
    monkeypatch.setattr(validation, "evaluate", evaluation)
    monkeypatch.setattr(validation, "save_model", saved)

    def step(
        train_loss: float,
        ade: float,
        *,
        fde: float = 5.0,
        component: float = 2.0,
    ) -> bool:
        evaluation.return_value = dict(ade=ade, fde=fde, samples=1)
        return selector(
            epoch=len(selector.metrics),
            model=Mock(),
            ema=Mock(),
            optimizer=Mock(param_groups=[{"lr": 0.001}]),
            scheduler=Mock(),
            logger=Mock(id=None),
            losses=dict(
                loss=train_loss,
                ego_planning_loss=component,
                neighbor_prediction_loss=train_loss - component,
            ),
            args=args,
        )

    return selector, step, saved, evaluation, args


def test_tenth_unimproved_epoch_stops_after_baseline(validation_epochs):
    selector, step, saved, _, _ = validation_epochs
    assert step(5.0, 5.0) is False
    assert selector.epochs_without_improvement == 0
    for count in range(1, 10):
        assert step(5.0, 5.0) is False
        assert selector.epochs_without_improvement == count
    assert step(5.0, 5.0) is True
    assert selector.epochs_without_improvement == 10
    assert selector.best["epoch"] == 1
    assert saved.call_count == 1
    metrics = json.loads((selector.run / "metrics.json").read_text())
    assert len(metrics) == 11
    assert metrics[-1]["epoch"] == 11


@pytest.mark.parametrize("improving", ["training", "validation"])
def test_either_metric_resets_patience_and_only_ade_selects_checkpoint(
    validation_epochs, improving
):
    selector, step, saved, _, _ = validation_epochs
    for _ in range(10):
        assert step(5.0, 5.0) is False
    loss, ade = (4.0, 6.0) if improving == "training" else (6.0, 4.0)
    assert step(loss, ade) is False
    assert selector.epochs_without_improvement == 0
    assert selector.best_train_loss == min(5.0, loss)
    assert selector.best["epoch"] == (1 if improving == "training" else 11)
    assert saved.call_count == (1 if improving == "training" else 2)
    for _ in range(9):
        assert step(loss, ade) is False
    assert step(loss, ade) is True
    assert len(selector.metrics) == 21


def test_improvement_requires_a_new_historical_minimum(validation_epochs):
    selector, step, _, _, _ = validation_epochs
    assert step(1.0, 1.0) is False
    assert step(3.0, 3.0) is False
    assert step(2.0, 2.0) is False
    assert selector.epochs_without_improvement == 2
    assert selector.best_train_loss == 1.0
    assert selector.best["epoch"] == 1


def test_fde_and_loss_components_do_not_reset_patience(validation_epochs):
    selector, step, _, _, _ = validation_epochs
    assert step(5.0, 5.0) is False
    for count in range(1, 11):
        stopped = step(5.0, 5.0, fde=5.0 - count / 10, component=2.0 - count / 10)
        assert stopped is (count == 10)
        assert selector.epochs_without_improvement == count


def test_reaching_epoch_limit_is_not_reported_as_early_stop(validation_epochs):
    selector, step, _, _, args = validation_epochs
    args.train_epochs = 11
    for _ in range(11):
        assert step(5.0, 5.0) is False
    assert selector.epochs_without_improvement == 10
    assert selector.stopped_early is False


@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_nonfinite_training_loss_fails_before_evaluation(validation_epochs, loss):
    selector, step, _, evaluation, _ = validation_epochs
    assert step(5.0, 5.0) is False
    evaluation.reset_mock()
    with pytest.raises(ValueError, match="Nonfinite training loss"):
        step(loss, 4.0)
    evaluation.assert_not_called()
    assert len(selector.metrics) == 1
    assert selector.epochs_without_improvement == 0
    assert selector.stopped_early is False


def test_training_loop_stops_with_real_validation_callback(
    validation_epochs, monkeypatch, tmp_path
):
    from src.training import train_predictor as entry

    selector, _, saved, evaluation, _ = validation_epochs
    args = entry.get_args(
        [
            "--device",
            "cpu",
            "--ddp",
            "false",
            "--train_epochs",
            "200",
            "--warm_up_epoch",
            "2",
            "--save_dir",
            str(tmp_path),
        ]
    )
    monkeypatch.setattr(entry, "DiffusionPlannerData", lambda *a: range(32))
    monkeypatch.setattr(entry, "DataLoader", lambda *a, **kw: [])
    monkeypatch.setattr(entry, "Diffusion_Planner", lambda args: torch.nn.Linear(1, 1))
    monkeypatch.setattr(entry, "StatePerturbation", lambda **kw: None)
    monkeypatch.setattr(entry, "Logger", lambda *a, **kw: Mock(id=None))

    def train_epoch(loader, model, optimizer, *a):
        optimizer.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        return {"loss": 5.0}, 5.0

    training = Mock(side_effect=train_epoch)
    monkeypatch.setattr(entry, "train_epoch", training)
    evaluation.return_value = dict(ade=5.0, fde=5.0, samples=1)
    entry.model_training(args, epoch_end_callback=selector)
    assert training.call_count == evaluation.call_count == 11
    assert selector.stopped_early is True
    assert selector.metrics[-1]["epoch"] == 11
    assert saved.call_count == 1
