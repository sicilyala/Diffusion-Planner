"""Exercise Shell output ownership without running training or changing its environment."""

from pathlib import Path
import os
import shutil
import subprocess

import pytest


@pytest.fixture
def launcher(tmp_path):
    root = tmp_path / "checkout with spaces"
    root.mkdir()
    (root / "dataset").mkdir()
    (root / "output/data_processing/prepare_mini/20261201_095419").mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    entry = root / "mini_polit.sh"
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "script/training/mini_polit.sh", entry
    )
    activate = root / ".venv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("echo activation-stdout\necho activation-stderr >&2\n")
    binary = root / "stubs"
    binary.mkdir()
    for name, body in {
        "uv": "echo sync-stdout\necho sync-stderr >&2\n",
        "python": 'echo python-stdout\necho python-stderr >&2\nprintf "%s\\n" "$@"\nexit "${TEST_TRAIN_EXIT:-0}"\n',
    }.items():
        path = binary / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)
    env = dict(os.environ, PATH=str(binary) + ":" + os.environ["PATH"])
    env.pop("DATASET_PATH", None)
    return root, entry, env


def test_exact_output_path_captures_both_streams_and_preserves_failure(launcher):
    root, entry, env = launcher
    target = root / "output/my run"
    env["TEST_TRAIN_EXIT"] = "7"
    result = subprocess.run(
        ["bash", str(entry), "--dataset_path", "dataset", "--output_path", str(target)],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 7
    logged = (target / "run.log").read_text()
    assert logged == result.stdout
    for stage in ("activation", "sync", "python"):
        for stream in ("stdout", "stderr"):
            assert f"{stage}-{stream}" in logged
    assert f"--output_path\n{target}\n" in logged
    assert list(target.iterdir()) == [target / "run.log"]
    repeated = subprocess.run(
        ["bash", str(entry), "--dataset_path", "dataset", "--output_path", str(target)],
        cwd=root,
        env=env,
        capture_output=True,
    )
    assert repeated.returncode != 0
    assert (target / "run.log").read_text() == logged


@pytest.mark.parametrize("epochs", [None, 17])
def test_default_output_created_once_by_shell(launcher, epochs):
    root, entry, env = launcher
    options = [] if epochs is None else ["--train_epochs", str(epochs)]
    result = subprocess.run(
        ["bash", str(entry), *options],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    runs = list((root / "output/training/mini_polit").iterdir())
    assert len(runs) == 1
    assert len(runs[0].name) == 15
    assert (runs[0] / "run.log").read_text() == result.stdout
    assert f"--output_path\n{runs[0]}\n" in result.stdout
    assert (
        f"--dataset_path\n{root / 'output/data_processing/prepare_mini/20261201_095419'}\n"
        in result.stdout
    )
    assert f"--train_epochs\n{200 if epochs is None else epochs}\n" in result.stdout


@pytest.mark.parametrize(
    "options",
    [
        ["--data_path", "raw"],
        ["--dataset_path"],
        ["--work_space", "."],
        ["dataset"],
    ],
)
def test_invalid_options_fail_before_environment_setup(launcher, options):
    root, entry, env = launcher
    result = subprocess.run(
        ["bash", str(entry), *options],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "activation" not in result.stdout
    assert not (root / "output/training").exists()


def test_output_cannot_write_into_input_dataset(launcher):
    root, entry, env = launcher
    result = subprocess.run(
        [
            "bash",
            str(entry),
            "--dataset_path",
            "dataset",
            "--output_path",
            "dataset/run",
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert not (root / "dataset/run").exists()
