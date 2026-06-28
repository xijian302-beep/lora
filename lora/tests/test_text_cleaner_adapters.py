from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.text_cleaner import NoopCleaner, PanelCleanerAdapter


def test_panelcleaner_dry_run_generates_command_without_execution(tmp_path: Path) -> None:
    image_path = tmp_path / "panel.png"
    Image.new("RGB", (64, 64), "white").save(image_path)
    adapter = PanelCleanerAdapter({"executable": "missing.exe", "save_mask": True}, dry_run=True)

    result = adapter.clean(image_path, tmp_path / "cleaned", tmp_path / "masks")

    assert result.errors == []
    assert result.warnings
    assert result.metadata["command"]


def test_noop_cleaner_copies_image(tmp_path: Path) -> None:
    image_path = tmp_path / "panel.png"
    Image.new("RGB", (64, 64), "white").save(image_path)

    result = NoopCleaner().clean(image_path, tmp_path / "cleaned")

    assert result.output_image is not None
    assert result.output_image.exists()
    assert result.cleaned is False
