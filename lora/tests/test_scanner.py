from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.scanner import scan_project_images
from lora_one_road.project import create_project, load_project


def test_scan_project_images_counts_supported_images(tmp_path: Path) -> None:
    input_dir = tmp_path / "input raw"
    output_dir = tmp_path / "projects"
    nested = input_dir / "nested"
    nested.mkdir(parents=True)
    Image.new("RGB", (16, 16), color="red").save(input_dir / "a.png")
    Image.new("RGB", (16, 16), color="blue").save(nested / "b.JPG")
    (input_dir / "notes.txt").write_text("not an image", encoding="utf-8")

    state = create_project("scan_case", input_dir, output_dir)
    result = scan_project_images(state)

    assert result.total_files == 3
    assert result.image_count == 2
    assert result.report_path.exists()

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["image_count"] == 2
    assert len(report["files"]) == 3
    image_record = next(file for file in report["files"] if file["file_name"] == "a.png")
    assert image_record["width"] == 16
    assert image_record["height"] == 16
    assert image_record["aspect_ratio"] == 1.0
    assert (state.project_dir / "input_raw" / "a.png").exists()

    loaded = load_project(state.project_dir)
    assert loaded.image_count_raw == 2
    assert loaded.current_stage == "scanned"
