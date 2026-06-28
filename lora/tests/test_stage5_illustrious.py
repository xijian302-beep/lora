from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from lora_one_road.cli import app
from lora_one_road.modules.reporter import generate_project_report
from lora_one_road.modules.sampler import generate_sample_config, run_sampling
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project


runner = CliRunner()


def _stage5_project(tmp_path: Path, with_image: bool = True):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("stage5_case", input_dir, output_dir, train_type="character", base_model_type="sdxl")
    state.trigger_word = "stage5_v1"
    state.image_count_raw = 1
    state.image_count_clean = 1
    state.generated_config_path = str(state.project_dir / "train_config" / "config.toml")
    state.last_train_command = f"accelerate launch train_network.py --config_file {state.generated_config_path}"
    state.save()
    (state.project_dir / "train_config" / "config.toml").write_text(
        f'train_data_dir = "{(state.project_dir / "dataset_captioned").as_posix()}"\n'
        f'output_dir = "{(state.project_dir / "output_lora").as_posix()}"\n'
        'caption_extension = ".txt"\n',
        encoding="utf-8",
    )
    (state.project_dir / "train_config" / "train_command.txt").write_text(state.last_train_command, encoding="utf-8")
    for report_name in ["scan_report.json", "clean_report.json", "caption_report.json"]:
        (state.project_dir / "report" / report_name).write_text('{"ok": true}', encoding="utf-8")
    if with_image:
        Image.new("RGB", (64, 64), "white").save(state.project_dir / "dataset_captioned" / "sample.png")
        (state.project_dir / "dataset_captioned" / "sample.txt").write_text("stage5_v1, test", encoding="utf-8")
    return state


def test_stage5_validate_checks_generated_files(tmp_path: Path) -> None:
    state = _stage5_project(tmp_path)
    generate_sample_config(state, base_model_type="ill", backend="dry-run")
    run_sampling(state, backend="dry-run")
    generate_project_report(state)

    result = validate_project(state.project_dir)

    assert result.fail_count == 0
    assert any(item.level == "PASS" and "sample_config.json exists" in item.message for item in result.items)
    assert any(item.level == "WARN" and "dry-run backend selected" in item.message for item in result.items)
    config = json.loads((state.project_dir / "report" / "sample_config.json").read_text(encoding="utf-8"))
    assert len(config["prompts"]) >= 8


def test_stage5_cli_fails_when_dataset_captioned_empty(tmp_path: Path) -> None:
    state = _stage5_project(tmp_path, with_image=False)

    result = runner.invoke(app, ["test-stage5", "--project", str(state.project_dir), "--base-model-type", "illustrious"])

    assert result.exit_code == 1
    assert "[FAIL] dataset_captioned found: 0 images" in result.output
