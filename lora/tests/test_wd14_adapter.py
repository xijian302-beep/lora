from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.captioner import TemplateCaptioner
from lora_one_road.modules.captioner.base import CaptionContext
from lora_one_road.modules.captioner.wd14_adapter import WD14Adapter
from lora_one_road.project import create_project


def test_wd14_dry_run_generates_command_and_falls_back(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("wd14_case", input_dir, output_dir, train_type="character")
    image_path = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    adapter = WD14Adapter({"python": "missing-python.exe", "script": "missing.py"}, dry_run=True, fallback=TemplateCaptioner())

    tags, warnings = adapter.generate_tags(image_path, CaptionContext(state, "trigger", "character"))

    assert tags == ["person", "looking at viewer"]
    assert warnings
    assert adapter.last_command
