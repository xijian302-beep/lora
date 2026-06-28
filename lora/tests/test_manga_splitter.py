from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.captioner import caption_project_images
from lora_one_road.modules.cropper import prepare_dataset_images
from lora_one_road.modules.deduper import dedupe_project_images
from lora_one_road.modules.manga_splitter import split_project_panels
from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project, load_project


def _make_state(tmp_path: Path, name: str = "manga_case"):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    return create_project(name, input_dir, output_dir, train_type="character", base_model_type="sdxl")


def _noise_image(size: tuple[int, int]) -> Image.Image:
    return Image.effect_noise(size, 100).convert("RGB")


def test_strip_mode_splits_long_image_into_multiple_panels(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "strip_case")
    _noise_image((320, 2400)).save(state.project_dir / "dataset_clean" / "long.png")

    result = split_project_panels(state, mode="strip", target_height=800, overlap=100, min_short_side=256)

    assert result.total_panels_accepted >= 3
    assert len(list((state.project_dir / "dataset_panels").glob("*.png"))) >= 3


def test_tile_mode_splits_large_image_into_multiple_panels(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "tile_case")
    _noise_image((1800, 1800)).save(state.project_dir / "dataset_clean" / "big.png")

    result = split_project_panels(state, mode="tile", tile_width=1024, tile_height=1024, overlap=128)

    assert result.total_panels_accepted == 4
    assert len(list((state.project_dir / "dataset_panels").glob("*.png"))) == 4


def test_small_panel_is_rejected(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "small_panel_case")
    image = Image.new("RGB", (800, 800), "white")
    image.paste("black", (20, 20, 80, 80))
    image.save(state.project_dir / "dataset_clean" / "page.png")

    result = split_project_panels(
        state,
        mode="panel",
        min_short_side=128,
        min_panel_area_ratio=0.001,
        fallback_to_tile=False,
    )

    assert result.total_panels_accepted == 0
    assert result.total_panels_rejected >= 1
    report = json.loads((state.project_dir / "report" / "panel_split_report.json").read_text(encoding="utf-8"))
    reasons = [panel["reject_reason"] for item in report["items"] for panel in item["panels"]]
    assert "panel_too_small" in reasons


def test_blank_panel_is_rejected(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "blank_panel_case")
    Image.new("RGB", (800, 800), "white").save(state.project_dir / "dataset_clean" / "blank.png")

    result = split_project_panels(
        state,
        mode="tile",
        tile_width=800,
        tile_height=800,
        min_panel_area_ratio=0.001,
        max_panel_area_ratio=1.0,
    )

    assert result.total_panels_accepted == 0
    assert result.total_panels_rejected == 1
    report = json.loads((state.project_dir / "report" / "panel_split_report.json").read_text(encoding="utf-8"))
    assert report["items"][0]["panels"][0]["reject_reason"] == "panel_blank"


def test_split_panels_updates_project_json(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "project_update_case")
    _noise_image((600, 1600)).save(state.project_dir / "dataset_clean" / "long.png")

    result = split_project_panels(state, mode="strip", target_height=800, overlap=0)

    loaded = load_project(state.project_dir)
    assert loaded.panel_split_enabled is True
    assert loaded.panel_split_mode == "strip"
    assert loaded.image_count_panels == result.total_panels_accepted
    assert loaded.panel_split_report_path == "report/panel_split_report.json"
    assert loaded.current_stage == "panels_split"


def test_prepare_dataset_prefers_dataset_panels_when_available(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "prepare_panel_case")
    _noise_image((512, 512)).save(state.project_dir / "dataset_clean" / "clean_only.png")
    _noise_image((512, 512)).save(state.project_dir / "dataset_panels" / "panel_only.png")

    result = prepare_dataset_images(state, mode="copy")

    assert result.source_stage == "panels"
    assert (state.project_dir / "dataset_captioned" / "panel_only.png").exists()
    assert not (state.project_dir / "dataset_captioned" / "clean_only.png").exists()


def test_validate_checks_panel_split_report(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "validate_panel_case")
    _noise_image((900, 900)).save(state.project_dir / "dataset_clean" / "page.png")
    split_project_panels(
        state,
        mode="tile",
        tile_width=512,
        tile_height=512,
        overlap=128,
        min_panel_area_ratio=0.001,
    )
    prepare_dataset_images(state, mode="copy")
    caption_project_images(state, trigger_word="manga_v1", train_type="character", caption_mode="template")
    generate_training_config(state, preset_name="sdxl_character")

    result = validate_project(state.project_dir)

    assert result.exit_code == 0
    assert any(item.level == "PASS" and "panel_split_report.json is valid JSON" in item.message for item in result.items)
    assert any(item.level == "PASS" and "all accepted panels exist" in item.message for item in result.items)


def test_dedupe_panels_updates_panel_split_report_for_validate(tmp_path: Path) -> None:
    state = _make_state(tmp_path, "dedupe_panel_report_case")
    image = _noise_image((512, 512))
    image.save(state.project_dir / "dataset_panels" / "page_panel_0001.png")
    image.save(state.project_dir / "dataset_panels" / "page_panel_0002.png")
    report_path = state.project_dir / "report" / "panel_split_report.json"
    report_path.write_text(
        json.dumps(
            {
                "project": state.project_name,
                "mode": "tile",
                "total_source_images": 1,
                "total_panels_detected": 2,
                "total_panels_accepted": 2,
                "total_panels_rejected": 0,
                "fallback_used_count": 0,
                "items": [
                    {
                        "source_image": "page.png",
                        "status": "ok",
                        "detected_count": 2,
                        "accepted_count": 2,
                        "rejected_count": 0,
                        "fallback_used": False,
                        "error": None,
                        "panels": [
                            {
                                "output_image": "page_panel_0001.png",
                                "bbox": [0, 0, 512, 512],
                                "width": 512,
                                "height": 512,
                                "area_ratio": 0.5,
                                "blank_ratio": 0.1,
                                "status": "accepted",
                                "reject_reason": None,
                            },
                            {
                                "output_image": "page_panel_0002.png",
                                "bbox": [0, 0, 512, 512],
                                "width": 512,
                                "height": 512,
                                "area_ratio": 0.5,
                                "blank_ratio": 0.1,
                                "status": "accepted",
                                "reject_reason": None,
                            },
                        ],
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    state.panel_split_enabled = True
    state.panel_split_mode = "tile"
    state.image_count_panels = 2
    state.panel_split_report_path = "report/panel_split_report.json"
    state.save()

    dedupe_project_images(state, source="panels", hash_threshold=0)
    prepare_dataset_images(state, mode="copy")
    caption_project_images(state, trigger_word="manga_v1", train_type="character", caption_mode="template")
    generate_training_config(state, preset_name="sdxl_character")

    result = validate_project(state.project_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert result.exit_code == 0
    assert report["total_panels_accepted"] == 1
    statuses = [panel["status"] for panel in report["items"][0]["panels"]]
    assert "duplicate" in statuses
