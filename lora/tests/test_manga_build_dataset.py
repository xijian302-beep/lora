from __future__ import annotations

from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from lora_one_road.cli import app
from lora_one_road.modules.manga_builder import manga_build_dataset
from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project, load_project


def _state_with_clean_page(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("manga_build_case", input_dir, output_dir, train_type="character")
    state.trigger_word = "manga_v1"
    state.save()
    Image.effect_noise((512, 512), 100).convert("RGB").save(state.project_dir / "dataset_clean" / "page.png")
    return state


def test_manga_build_dataset_with_none_detector_accepts_panel(tmp_path: Path) -> None:
    state = _state_with_clean_page(tmp_path)

    result = manga_build_dataset(
        state,
        panel_detector="none",
        text_cleaner="none",
        captioner="template",
        dry_run=False,
        generate_contact_sheet=True,
    )
    generate_training_config(load_project(state.project_dir), preset_name="sdxl_character")
    validation = validate_project(state.project_dir)

    assert result.image_count_panels_raw == 1
    assert result.image_count_panels_accepted == 1
    assert (state.project_dir / "report" / "panel_quality_report.json").exists()
    assert (state.project_dir / "report" / "contact_sheets" / "accepted_sheet_001.jpg").exists()
    assert validation.exit_code == 0


def test_fallback_panel_does_not_enter_accepted(tmp_path: Path) -> None:
    state = _state_with_clean_page(tmp_path)

    result = manga_build_dataset(
        state,
        panel_detector="opencv-fallback",
        text_cleaner="none",
        captioner="template",
        dry_run=False,
        generate_contact_sheet=True,
    )

    assert result.fallback_panel_count > 0
    assert result.image_count_panels_accepted == 0
    assert result.image_count_panels_needs_review > 0


def test_reset_stage_manga_does_not_delete_dataset_clean(tmp_path: Path) -> None:
    state = _state_with_clean_page(tmp_path)
    manga_build_dataset(state, panel_detector="none", text_cleaner="none", captioner="template", dry_run=False)
    runner = CliRunner()

    result = runner.invoke(app, ["reset-stage", "--project", str(state.project_dir), "--stage", "manga"])

    assert result.exit_code == 0
    assert (state.project_dir / "dataset_clean" / "page.png").exists()
    assert not (state.project_dir / "dataset_captioned").exists()
