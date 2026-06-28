from __future__ import annotations

import numpy as np
from PIL import Image

from lora_one_road.utils.cv_utils import canny_edge_density, laplacian_variance


def _gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"))


def blank_ratio(image: Image.Image, white_threshold: int = 245) -> float:
    pixels = _gray(image)
    if pixels.size == 0:
        return 1.0
    return float(np.mean(pixels >= white_threshold))


def black_ratio(image: Image.Image, black_threshold: int = 10) -> float:
    pixels = _gray(image)
    if pixels.size == 0:
        return 1.0
    return float(np.mean(pixels <= black_threshold))


def white_ratio(image: Image.Image, white_threshold: int = 245) -> float:
    return blank_ratio(image, white_threshold=white_threshold)


def grayscale_mean(image: Image.Image) -> float:
    pixels = _gray(image)
    return float(np.mean(pixels)) if pixels.size else 0.0


def grayscale_std(image: Image.Image) -> float:
    pixels = _gray(image)
    return float(np.std(pixels)) if pixels.size else 0.0


def edge_density(image: Image.Image) -> float:
    return canny_edge_density(image)


def blur_score(image: Image.Image) -> float:
    return laplacian_variance(image)


def mask_ratio(mask: Image.Image) -> float:
    pixels = _gray(mask)
    if pixels.size == 0:
        return 0.0
    return float(np.mean(pixels > 0))


def before_after_diff_ratio(before: Image.Image, after: Image.Image, threshold: int = 8) -> float:
    left = _gray(before)
    right = _gray(after.resize(before.size))
    if left.size == 0:
        return 0.0
    return float(np.mean(np.abs(left.astype("int16") - right.astype("int16")) > threshold))
