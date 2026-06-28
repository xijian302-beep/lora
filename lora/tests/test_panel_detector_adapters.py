from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.panel_detector import MagiAdapter, OpenCVFallbackPanelDetector


def test_opencv_fallback_panel_marks_fallback_metadata(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    image = Image.new("RGB", (512, 512), "white")
    image.paste("black", (50, 50, 450, 450))
    image.save(path)

    result = OpenCVFallbackPanelDetector().detect(path)

    assert result.backend == "opencv-fallback"
    assert result.panels
    assert all(panel.source == "opencv_fallback" for panel in result.panels)
    assert all(panel.metadata["fallback"] is True for panel in result.panels)


def test_magi_dry_run_generates_command_without_execution(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (64, 64), "white").save(path)
    adapter = MagiAdapter({"python": "missing-python.exe", "script": "missing.py"}, dry_run=True)

    result = adapter.detect(path)

    assert result.errors == []
    assert result.warnings
    assert adapter.last_command


def test_magi_execute_without_config_returns_error(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    Image.new("RGB", (64, 64), "white").save(path)
    adapter = MagiAdapter({}, dry_run=False)

    result = adapter.detect(path)

    assert result.errors
    assert "Magi is not configured" in result.errors[0]
