from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from lora_one_road.modules.trainer_runner import run_training
from lora_one_road.project import create_project, load_project


def _project_with_command(tmp_path: Path, command: str):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("runner_case", input_dir, output_dir)
    command_path = state.project_dir / "train_config" / "train_command.txt"
    command_path.write_text(command + "\n", encoding="utf-8")
    return state


def test_train_dry_run_loads_and_saves_command(tmp_path: Path) -> None:
    command = subprocess.list2cmdline([sys.executable, "-c", "print('hello')"])
    state = _project_with_command(tmp_path, command)
    output: list[str] = []

    result = run_training(state, dry_run=True, output_callback=output.append)

    assert result.status == "dry_run"
    assert result.command == command
    assert output == [command]
    loaded = load_project(state.project_dir)
    assert loaded.last_train_command == command
    assert loaded.current_stage == "train_dry_run"


def test_train_dry_run_handles_utf8_bom_command_file(tmp_path: Path) -> None:
    command = subprocess.list2cmdline([sys.executable, "-c", "print('hello')"])
    state = _project_with_command(tmp_path, command)
    command_path = state.project_dir / "train_config" / "train_command.txt"
    command_path.write_bytes(("\ufeff" + command + "\n").encode("utf-8"))

    result = run_training(state, dry_run=True)

    assert result.command == command


def test_train_real_run_writes_stdout_stderr_to_log(tmp_path: Path) -> None:
    script = "import sys; print('hello stdout'); print('hello stderr', file=sys.stderr)"
    command = subprocess.list2cmdline([sys.executable, "-c", script])
    state = _project_with_command(tmp_path, command)
    output: list[str] = []

    result = run_training(state, dry_run=False, output_callback=output.append)

    assert result.status == "succeeded"
    assert result.return_code == 0
    log_text = result.log_path.read_text(encoding="utf-8")
    assert "hello stdout" in log_text
    assert "hello stderr" in log_text
    assert any("hello stdout" in line for line in output)
    assert any("hello stderr" in line for line in output)
    loaded = load_project(state.project_dir)
    assert loaded.current_stage == "trained"
    assert loaded.last_train_command == command


def test_train_failure_writes_error_report(tmp_path: Path) -> None:
    script = "import sys; print('before fail'); sys.exit(7)"
    command = subprocess.list2cmdline([sys.executable, "-c", script])
    state = _project_with_command(tmp_path, command)

    result = run_training(state, dry_run=False)

    assert result.status == "failed"
    assert result.return_code == 7
    assert result.error_report_path is not None
    report = json.loads(result.error_report_path.read_text(encoding="utf-8"))
    assert report["stage"] == "train"
    assert report["error_type"] == "process_failed"
    assert report["return_code"] == 7
    assert report["command"] == command
    loaded = load_project(state.project_dir)
    assert loaded.current_stage == "train_failed"
