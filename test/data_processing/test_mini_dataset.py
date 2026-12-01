"""Validate the persisted dataset contract before any training begins."""

import json

import numpy as np
import pytest

from src.common.json_io import write_json
from src.data_processing.mini_dataset import read_dataset


def test_dataset_is_reusable_and_read_only(prepared_dataset):
    dataset, features = prepared_dataset
    before = {
        p.relative_to(dataset): p.read_bytes()
        for p in dataset.rglob("*")
        if p.is_file()
    }
    first = read_dataset(dataset, features)
    assert first == read_dataset(dataset, features)
    assert first[1] == {
        split: [f"{split}.npz"] for split in ("train", "validation", "test")
    }
    assert before == {
        p.relative_to(dataset): p.read_bytes()
        for p in dataset.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize(
    "problem",
    [
        "incomplete",
        "missing_list",
        "missing_sample",
        "empty",
        "overlap",
        "features",
        "legacy",
        "missing_field",
        "shape",
        "nonfinite",
    ],
)
def test_invalid_artifact_is_rejected(prepared_dataset, problem):
    dataset, features = prepared_dataset
    if problem == "incomplete":
        write_json(dataset / "summary.json", dict(completed=False))
    elif problem == "missing_list":
        (dataset / "test_files.json").rename(dataset / "not_a_list.json")
    elif problem == "missing_sample":
        (dataset / "samples/test.npz").rename(dataset / "samples/missing.npz")
    elif problem == "empty":
        write_json(dataset / "test_files.json", [])
    elif problem == "overlap":
        scenes = json.loads((dataset / "test_scenes.json").read_text())
        scenes[0]["scene_token"] = "train"
        write_json(dataset / "test_scenes.json", scenes)
    elif problem == "features":
        features = dict(features, agent_num=16)
    elif problem == "legacy":
        write_json(dataset / "args.json", dict(configuration={}))
    else:
        path = dataset / "samples/test.npz"
        with np.load(path) as source:
            values = {key: source[key] for key in source.files}
        if problem == "missing_field":
            values.pop("ego_current_state")
        else:
            values["ego_current_state"] = (
                np.zeros(9) if problem == "shape" else np.full(10, np.nan)
            )
        np.savez(path, **values)
    with pytest.raises((ValueError, FileNotFoundError)):
        read_dataset(dataset, features)
