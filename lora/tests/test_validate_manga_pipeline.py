from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.captioner import caption_project_images
from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project


def test_validate_blocks_raw_panels_directly_captioned(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("bad_manga_case", input_dir, output_dir, train_type="character")
    state.trigger_word = "manga_v1"
    raw = state.project_dir / "dataset_panels_raw" / "raw_panel.png"
    raw.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((512, 512), 100).convert("RGB").save(raw)
    (state.project_dir / "dataset_captioned").mkdir(parents=True, exist_ok=True)
    Image.open(raw).save(state.project_dir / "dataset_captioned" / "raw_panel.png")
    caption_project_images(state, "manga_v1", "character", "template")
    accepted = state.project_dir / "dataset_panels_accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((512, 512), 100).convert("RGB").save(accepted / "accepted.png")
    (state.project_dir / "report" / "contact_sheets").mkdir(parents=True, exist_ok=True)
    for name in ["accepted_sheet_001.jpg", "needs_review_sheet_001.jpg", "rejected_sheet_001.jpg"]:
        Image.new("RGB", (32, 32), "white").save(state.project_dir / "report" / "contact_sheets" / name)
    (state.project_dir / "report" / "panel_quality_report.json").write_text(json.dumps({"items": []}), encoding="utf-8")
    generate_training_config(state, "sdxl_character")
    state.manga_pipeline_enabled = True
    state.image_count_panels_accepted = 1
    state.save()

    result = validate_project(state.project_dir)

    assert result.exit_code == 1
    assert any("dataset_panels_raw images are not directly captioned" in item.message for item in result.items if item.level == "FAIL")
