from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageOps


def open_image_safe(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            return image.copy()
    except (OSError, ValueError):
        return None


def save_image_safe(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def convert_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def copy_image(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def crop_by_bbox(image: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    x, y, width, height = bbox
    return image.crop((x, y, x + width, y + height))


def resize_keep_aspect(image: Image.Image, target_short_side: int) -> Image.Image:
    width, height = image.size
    short_side = max(1, min(width, height))
    scale = target_short_side / short_side
    return image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)


def make_thumbnail(image: Image.Image, size: tuple[int, int] = (256, 256)) -> Image.Image:
    thumb = image.copy()
    thumb.thumbnail(size, Image.Resampling.LANCZOS)
    return thumb
