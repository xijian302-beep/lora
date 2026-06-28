from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.utils.image_io import crop_by_bbox, make_thumbnail, open_image_safe, resize_keep_aspect, save_image_safe


def test_crop_by_bbox_crops_expected_region(tmp_path: Path) -> None:
    image = Image.new("RGB", (100, 80), "white")
    cropped = crop_by_bbox(image, (10, 15, 30, 20))

    assert cropped.size == (30, 20)


def test_image_io_open_save_resize_thumbnail(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    save_image_safe(Image.new("RGB", (100, 50), "red"), path)

    image = open_image_safe(path)
    assert image is not None
    assert resize_keep_aspect(image, 25).size == (50, 25)
    assert max(make_thumbnail(image, (20, 20)).size) <= 20
