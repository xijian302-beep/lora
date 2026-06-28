from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.cropper import prepare_dataset_images
from lora_one_road.project import create_project, load_project


def test_prepare_dataset_copy_writes_crop_report(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("crop_case", input_dir, output_dir)
    Image.effect_noise((640, 800), 100).convert("RGB").save(state.project_dir / "dataset_clean" / "portrait.png")

    result = prepare_dataset_images(state, mode="copy")

    assert result.output_count == 1
    assert (state.project_dir / "dataset_captioned" / "portrait.png").exists()
    report = json.loads((state.project_dir / "report" / "crop_report.json").read_text(encoding="utf-8"))
    assert report["images"][0]["bucket_group"] == "portrait"

    loaded = load_project(state.project_dir)
    assert loaded.image_count_captioned == 1
    assert loaded.current_stage == "dataset_prepared"


def test_prepare_dataset_resize_keeps_aspect_ratio(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("resize_case", input_dir, output_dir)
    Image.effect_noise((600, 900), 100).convert("RGB").save(state.project_dir / "dataset_clean" / "resize.png")

    result = prepare_dataset_images(state, mode="resize", target_short_side=512)

    assert result.output_count == 1
    with Image.open(state.project_dir / "dataset_captioned" / "resize.png") as image:
        assert min(image.size) == 512
        assert image.size[0] < image.size[1]

