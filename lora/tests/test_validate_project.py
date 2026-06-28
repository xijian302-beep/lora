from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project


def _write_valid_stage_reports(project_dir: Path, include_duplicate: bool = True) -> None:
    report_dir = project_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "scan_report.json",
        "clean_report.json",
        "crop_report.json",
        "caption_report.json",
    ]:
        (report_dir / name).write_text('{"ok": true}\n', encoding="utf-8")
    if include_duplicate:
        (report_dir / "duplicate_report.json").write_text('{"ok": true}\n', encoding="utf-8")


def _make_project(tmp_path: Path, include_caption: bool = True, caption: str = "mychar_v1, person"):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects with spaces"
    input_dir.mkdir()
    state = create_project("validate_case", input_dir, output_dir, train_type="character", base_model_type="sdxl")
    image_path = state.project_dir / "dataset_captioned" / "sample image.png"
    Image.effect_noise((640, 640), 100).convert("RGB").save(image_path)
    if include_caption:
        image_path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    state.trigger_word = "mychar_v1"
    state.train_type = "character"
    state.image_count_captioned = 1
    state.save()
    _write_valid_stage_reports(state.project_dir)
    generate_training_config(state, preset_name="sdxl_character")
    return state


def _levels_and_messages(result):
    return [(item.level, item.message) for item in result.items]


def test_missing_project_json_fails(tmp_path: Path) -> None:
    project_dir = tmp_path / "missing_project_json"
    project_dir.mkdir()

    result = validate_project(project_dir)

    assert result.exit_code == 1
    assert ("FAIL", "project.json exists") in _levels_and_messages(result)


def test_missing_caption_fails(tmp_path: Path) -> None:
    state = _make_project(tmp_path, include_caption=False)

    result = validate_project(state.project_dir)

    assert result.exit_code == 1
    assert any(item.level == "FAIL" and "missing captions" in item.message for item in result.items)


def test_caption_without_trigger_word_fails(tmp_path: Path) -> None:
    state = _make_project(tmp_path, caption="person, looking at viewer")

    result = validate_project(state.project_dir)

    assert result.exit_code == 1
    assert any(item.level == "FAIL" and "do not start with trigger_word" in item.message for item in result.items)


def test_missing_duplicate_report_warns_only(tmp_path: Path) -> None:
    state = _make_project(tmp_path)
    duplicate_report = state.project_dir / "report" / "duplicate_report.json"
    duplicate_report.unlink()

    result = validate_project(state.project_dir)

    assert result.exit_code == 0
    assert any(item.level == "WARN" and "duplicate_report.json not found" in item.message for item in result.items)
    assert not any(item.level == "FAIL" for item in result.items)


def test_complete_project_passes(tmp_path: Path) -> None:
    state = _make_project(tmp_path)

    result = validate_project(state.project_dir)

    assert result.exit_code == 0
    assert not any(item.level == "FAIL" for item in result.items)
    assert any(item.level == "PASS" and "all images have matching captions" in item.message for item in result.items)
    assert any(item.level == "PASS" and "train_command.txt quotes Windows path with spaces" in item.message for item in result.items)
