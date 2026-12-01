from argparse import Namespace
import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.training.validation import displacement_errors, evaluate


def test_displacement_metric_known_values():
    ade, fde = displacement_errors(
        torch.tensor([[[3.0, 4.0], [0.0, 0.0]]]), torch.zeros(1, 2, 2)
    )
    assert ade.item() == 2.5
    assert fde.item() == 0


class DummyModel(torch.nn.Module):
    def forward(self, inputs):
        size = inputs["ego_current_state"].shape[0]
        torch.rand(4)
        random.random()
        np.random.rand()
        return {}, {"prediction": torch.zeros(size, 1, 2, 4)}


def test_evaluation_weights_tail_and_restores_rng_and_mode():
    model = DummyModel().train()

    def batch(size, x):
        values = [torch.zeros(size, 2) for _ in range(11)]
        values[1] = torch.zeros(size, 2, 3)
        values[1][..., 0] = x
        return values

    args = Namespace(device="cpu", observation_normalizer=lambda value: value)
    rng = torch.get_rng_state().clone()
    py = random.getstate()
    np_state = np.random.get_state()
    result = evaluate(model, [batch(2, 1), batch(1, 4)], args, 123)
    assert result == {"ade": 2.0, "fde": 2.0, "samples": 3}
    assert model.training
    assert torch.equal(rng, torch.get_rng_state())
    assert py == random.getstate()
    assert np.array_equal(np_state[1], np.random.get_state()[1])
    assert result == evaluate(model, [batch(2, 1), batch(1, 4)], args, 123)
    with pytest.raises(ValueError, match="Nonfinite"):
        evaluate(model, [batch(1, float("nan"))], args, 123)


def test_save_model_default_and_single_filename(tmp_path):
    from diffusion_planner.utils.train_utils import save_model

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    save_model(model, optimizer, scheduler, str(tmp_path), 0, 1.0, None, model)
    assert {p.name for p in tmp_path.iterdir()} == {
        "latest.pth",
        "model_epoch_1_trainloss_1.0000.pth",
    }
    target = tmp_path / "single"
    target.mkdir()
    save_model(
        model,
        optimizer,
        scheduler,
        str(target),
        0,
        1.0,
        None,
        model,
        filename="best.pth",
    )
    assert [p.name for p in target.iterdir()] == ["best.pth"]


def test_best_ema_reloads_and_test_uses_separate_split(
    prepared_dataset, tmp_path, monkeypatch
):
    import json
    from src.training import validation
    from diffusion_planner.model import diffusion_planner

    dataset, _ = prepared_dataset

    class ZeroModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("value", torch.tensor(0.0))

        def forward(self, inputs):
            size = inputs["ego_current_state"].shape[0]
            return {}, {"prediction": torch.zeros(size, 1, 80, 4) + self.value}

    args = Namespace(
        device="cpu",
        observation_normalizer=lambda x: x,
        agent_num=32,
        predicted_neighbor_num=10,
        future_len=80,
        batch_size=2,
        num_workers=0,
        seed=12,
    )
    run = tmp_path / "run"
    run.mkdir()
    selector = validation.BestValidation(run, args, dataset_path=dataset)
    assert selector.loader.dataset.data_dir == str(dataset / "samples")
    assert selector.loader.drop_last is False
    selector.best = dict(epoch=2, validation=dict(ade=0.0, fde=0.0))
    torch.save(
        dict(
            model={"value": torch.tensor(9.0)},
            ema_state_dict={"value": torch.tensor(0.0)},
            epoch=2,
        ),
        run / "checkpoints/best.pth",
    )
    monkeypatch.setattr(
        diffusion_planner, "Diffusion_Planner", lambda args: ZeroModel()
    )
    spy = Mock(wraps=validation.evaluate)
    monkeypatch.setattr(validation, "evaluate", spy)
    assert selector.verify(args)["best_epoch"] == 2
    result = selector.test(args)
    assert result["ade"] == result["fde"] == 0.0
    assert result["samples"] == 1
    assert result["test_seed"] == 15
    assert result["best_epoch"] == 2
    assert result == json.loads((run / "test_metrics.json").read_text())
    assert spy.call_count == 2
    assert spy.call_args_list[0].args[3] == 14
    assert spy.call_args_list[1].args[1].dataset.data_list == ["test.npz"]


def test_original_training_defaults_and_callback(monkeypatch, tmp_path):
    from src.training import train_predictor as entry
    import json

    path = tmp_path / "files.json"
    path.write_text(json.dumps([]))
    # Tiny stand-ins isolate the orchestration contract from model computation.
    args = entry.get_args(
        [
            "--device",
            "cpu",
            "--ddp",
            "false",
            "--train_epochs",
            "3",
            "--warm_up_epoch",
            "2",
            "--save_utd",
            "1",
            "--save_dir",
            str(tmp_path),
        ]
    )
    monkeypatch.setattr(entry, "DiffusionPlannerData", lambda *a: range(17))
    loaders = []

    def loader(*a, **kw):
        loaders.append(kw)
        return []

    monkeypatch.setattr(entry, "DataLoader", loader)
    monkeypatch.setattr(entry, "Diffusion_Planner", lambda args: torch.nn.Linear(1, 1))
    monkeypatch.setattr(entry, "StatePerturbation", lambda **kw: None)
    monkeypatch.setattr(entry, "train_epoch", lambda *a: ({"loss": 1.0}, 1.0))
    monkeypatch.setattr(entry, "Logger", lambda *a, **kw: Mock(id=None))
    saved = Mock()
    monkeypatch.setattr(entry, "save_model", saved)
    entry.model_training(args)
    assert saved.call_count == 3
    assert loaders[0]["drop_last"] is True
    callback = Mock()
    saved.reset_mock()
    entry.model_training(args, epoch_end_callback=callback)
    assert callback.call_count == 3
    assert saved.call_count == 0
    for result in (None, False):
        callback = Mock(return_value=result)
        entry.model_training(args, epoch_end_callback=callback)
        assert callback.call_count == 3
    train = Mock(return_value=({"loss": 1.0}, 1.0))
    monkeypatch.setattr(entry, "train_epoch", train)
    callback = Mock(side_effect=[None, True])
    entry.model_training(args, epoch_end_callback=callback)
    assert callback.call_count == train.call_count == 2
    assert saved.call_count == 0


def test_best_checkpoint_selection_and_ties(monkeypatch, tmp_path):
    from src.training.validation import BestValidation
    from src.training import validation

    monkeypatch.setattr(validation, "evaluation_loader", lambda *a: [])
    selector = BestValidation(tmp_path, Namespace(seed=10), dataset_path=tmp_path)
    scores = iter([3.0, 1.0, 1.0, 2.0, float("nan")])

    def evaluation(*a):
        score = next(scores)
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation error")
        return dict(ade=score, fde=score, samples=1)

    monkeypatch.setattr(validation, "evaluate", evaluation)
    import diffusion_planner.utils.train_utils as utils

    save = Mock()
    monkeypatch.setattr(validation, "save_model", save)
    assert utils.save_model is not save
    optimizer = Mock(param_groups=[{"lr": 0.001}])
    for epoch in range(4):
        selector(
            epoch=epoch,
            model=Mock(),
            ema=Mock(),
            optimizer=optimizer,
            scheduler=Mock(),
            logger=Mock(id=None),
            losses={"loss": 1.0},
            args=Mock(),
        )
    assert selector.best["epoch"] == 2
    assert save.call_count == 2
    with pytest.raises(ValueError, match="Nonfinite"):
        selector(
            epoch=4,
            model=Mock(),
            ema=Mock(),
            optimizer=optimizer,
            scheduler=Mock(),
            logger=Mock(id=None),
            losses={"loss": 1.0},
            args=Mock(),
        )
    assert selector.best["epoch"] == 2
