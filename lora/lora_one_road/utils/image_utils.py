from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def safe_open_image(path: Path) -> Image.Image | None:
    """Open and fully load an image without leaking file handles."""
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image.load()
            return image.copy()
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        logger.warning("Could not open image %s: %s", path, exc)
        return None


def get_image_metadata(path: Path) -> tuple[int | None, int | None, str | None, float | None, str | None]:
    image = safe_open_image(path)
    if image is None:
        return None, None, None, None, "could_not_open"
    width, height = image.size
    aspect_ratio = round(width / height, 6) if height else None
    image_format = (image.format or path.suffix.lstrip(".")).lower()
    return width, height, image_format, aspect_ratio, None


def is_solid_color(image: Image.Image) -> bool:
    rgb_image = image.convert("RGB")
    extrema = rgb_image.getextrema()
    return all(channel_min == channel_max for channel_min, channel_max in extrema)


def calculate_blur_score(image: Image.Image) -> float:
    rgb_image = image.convert("RGB")
    image_array = np.array(rgb_image)
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


HashMethod = Literal["phash", "ahash", "dhash", "whash"]


def calculate_image_hash(path: Path, method: HashMethod = "phash") -> imagehash.ImageHash | None:
    image = safe_open_image(path)
    if image is None:
        return None

    hashers = {
        "phash": imagehash.phash,
        "ahash": imagehash.average_hash,
        "dhash": imagehash.dhash,
        "whash": imagehash.whash,
    }
    return hashers[method](image)


def resize_to_short_side(image: Image.Image, target_short_side: int) -> Image.Image:
    width, height = image.size
    short_side = min(width, height)
    if short_side == 0:
        raise ValueError("Image has zero-size dimension")
    scale = target_short_side / short_side
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def center_crop_square(image: Image.Image, target_size: int) -> Image.Image:
    width, height = image.size
    crop_side = min(width, height)
    left = (width - crop_side) // 2
    top = (height - crop_side) // 2
    cropped = image.crop((left, top, left + crop_side, top + crop_side))
    return cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)
