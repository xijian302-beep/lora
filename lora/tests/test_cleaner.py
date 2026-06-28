from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.cleaner import clean_project_images
from lora_one_road.modules.scanner import scan_project_images
from lora_one_road.project import create_project, load_project


def _textured_image(size: tuple[int, int] = (640, 640)) -> Image.Image:
    return Image.effect_noise(size, 100).convert("RGB")


def test_bad_image_is_rejected_without_crashing(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    (input_dir / "broken.jpg").write_bytes(b"not a real image")

    state = create_project("bad_case", input_dir, output_dir)
    scan_project_images(state)
    result = clean_project_images(state, min_short_side=512, blur_threshold=0)

    assert result.accepted_count == 0
    assert result.rejected_counts["corrupted"] == 1
    assert any((state.project_dir / "rejected" / "corrupted").iterdir())


def test_small_image_goes_to_too_small(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    _textured_image((128, 128)).save(input_dir / "small.png")

    state = create_project("small_case", input_dir, output_dir)
    scan_project_images(state)
    result = clean_project_images(state, min_short_side=512, blur_threshold=0)

    assert result.accepted_count == 0
    assert result.rejected_counts["too_small"] == 1
    assert (state.project_dir / "rejected" / "too_small" / "small.png").exists()


def test_clean_updates_project_json(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    _textured_image().save(input_dir / "good.png")
    _textured_image((128, 128)).save(input_dir / "small.png")

    state = create_project("clean_state_case", input_dir, output_dir)
    scan_project_images(state)
    result = clean_project_images(state, min_short_side=512, blur_threshold=0)

    assert result.accepted_count == 1
    loaded = load_project(state.project_dir)
    assert loaded.image_count_raw == 2
    assert loaded.image_count_clean == 1
    assert loaded.rejected_counts["too_small"] == 1
    assert loaded.current_stage == "cleaned"

    report = json.loads((state.project_dir / "report" / "clean_report.json").read_text(encoding="utf-8"))
    assert len(report["images"]) == 2

