from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.cleaner import clean_project_images
from lora_one_road.modules.deduper import dedupe_project_images
from lora_one_road.modules.scanner import scan_project_images
from lora_one_road.project import create_project, load_project


def test_duplicate_image_goes_to_rejected_duplicate(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    image = Image.effect_noise((640, 640), 100).convert("RGB")
    image.save(input_dir / "first.png")
    image.save(input_dir / "second.png")

    state = create_project("dupe_case", input_dir, output_dir)
    scan_project_images(state)
    clean_project_images(state, min_short_side=512, blur_threshold=0)
    result = dedupe_project_images(state, hash_threshold=0)

    assert result.kept_count == 1
    assert result.duplicate_count == 1
    assert len(list((state.project_dir / "dataset_clean").glob("*.png"))) == 1
    assert len(list((state.project_dir / "rejected" / "duplicate").glob("*.png"))) == 1

    loaded = load_project(state.project_dir)
    assert loaded.image_count_clean == 1
    assert loaded.rejected_counts["duplicate"] == 1
    assert loaded.current_stage == "deduped"
