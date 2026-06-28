from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from lora_one_road.utils.image_utils import SUPPORTED_IMAGE_EXTENSIONS


def list_supported_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]


def image_blank_ratio(image: Image.Image, white_threshold: int = 245) -> float:
    grayscale = image.convert("L")
    pixels = np.asarray(grayscale)
    if pixels.size == 0:
        return 1.0
    return float(np.mean(pixels >= white_threshold))


def is_blank_image(image: Image.Image, blank_threshold: float = 0.985) -> bool:
    grayscale = image.convert("L")
    pixels = np.asarray(grayscale)
    if pixels.size == 0:
        return True
    if float(np.std(pixels)) < 3.0:
        return True
    return image_blank_ratio(image) >= blank_threshold


def clamp_bbox(x: int, y: int, width: int, height: int, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    left = max(0, x)
    top = max(0, y)
    right = min(image_width, x + width)
    bottom = min(image_height, y + height)
    return left, top, max(0, right - left), max(0, bottom - top)
