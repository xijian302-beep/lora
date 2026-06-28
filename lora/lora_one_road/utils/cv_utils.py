from __future__ import annotations

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]


def require_cv2() -> object:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for this operation. Install opencv-python-headless.")
    return cv2


def _gray_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"))


def laplacian_variance(image: Image.Image) -> float:
    cv = require_cv2()
    return float(cv.Laplacian(_gray_array(image), cv.CV_64F).var())


def canny_edge_density(image: Image.Image, low: int = 100, high: int = 200) -> float:
    cv = require_cv2()
    edges = cv.Canny(_gray_array(image), low, high)
    return float(np.mean(edges > 0))


def threshold_image(image: Image.Image) -> np.ndarray:
    cv = require_cv2()
    gray = _gray_array(image)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary


def connected_components(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    cv = require_cv2()
    return cv.connectedComponentsWithStats(mask)


def dilate_mask(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    cv = require_cv2()
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
    return cv.dilate(mask, kernel, iterations=iterations)


def erode_mask(mask: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    cv = require_cv2()
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
    return cv.erode(mask, kernel, iterations=iterations)


def optional_cv_inpaint(image: Image.Image, mask: np.ndarray, radius: int = 3) -> Image.Image:
    cv = require_cv2()
    array = np.asarray(image.convert("RGB"))
    result = cv.inpaint(array, mask.astype("uint8"), radius, cv.INPAINT_TELEA)
    return Image.fromarray(result)
