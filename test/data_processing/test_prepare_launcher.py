"""Exercise preprocessing CLI, output ownership and logging without the SDK."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture
def launcher(tmp_path):
    root = tmp_path / "checkout with spaces"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    entry = root / "prepare_mini.sh"
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "script/data_processing/prepare_mini.sh",
        entry,
    )
    activate = root / ".venv/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.write_text("echo activated\n")
    binary = root / "stubs"
    binary.mkdir()
    for name, body in {
        "uv": "echo synced\n",
        "python": 'printf "%s\\n" "$@"\necho python-stderr >&2\nexit "${TEST_PREPARE_EXIT:-0}"\n',
    }.items():
        path = binary / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)
    return root, entry, dict(os.environ, PATH=str(binary) + ":" + os.environ["PATH"])


def test_defaults_create_one_dataset_and_log_both_streams(launcher):
    root, entry, env = launcher
    result = subprocess.run(
        ["bash", str(entry)], cwd=root, env=env, text=True, capture_output=True
    )
    assert result.returncode == 0
    runs = list((root / "output/data_processing/prepare_mini").iterdir())
    assert len(runs) == 1
    assert (runs[0] / "run.log").read_text() == result.stdout
    assert "python-stderr" in result.stdout
    assert "src.data_processing.prepare_mini" in result.stdout
    assert "--seed\n3407" in result.stdout
    assert "gpu" not in result.stdout.lower()


def test_failure_preserves_exit_code_and_existing_output(launcher):
    root, entry, env = launcher
    env["TEST_PREPARE_EXIT"] = "7"
    command = ["bash", str(entry), "--seed", "12", "--output_path", "output/my dataset"]
    first = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
    assert first.returncode == 7
    log = root / "output/my dataset/run.log"
    before = log.read_bytes()
    second = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
    assert second.returncode != 0
    assert log.read_bytes() == before


@pytest.mark.parametrize(
    "options",
    [
        ["--gpu_id", "0"],
        ["--seed", "-1"],
        ["--data_path"],
        ["--work_space", "."],
        ["raw"],
        ["--output_path", "data/run"],
        ["--data_path", "output/raw", "--output_path", "output/raw/run"],
    ],
)
def test_rejects_invalid_arguments_before_setup(launcher, options):
    root, entry, env = launcher
    result = subprocess.run(
        ["bash", str(entry), *options],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "activated" not in result.stdout
    assert not (root / "output").exists()
