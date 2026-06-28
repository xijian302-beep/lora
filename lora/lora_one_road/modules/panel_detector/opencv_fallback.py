from __future__ import annotations

from pathlib import Path

import numpy as np

from lora_one_road.modules.panel_detector.base import PanelBox, PanelDetectionResult
from lora_one_road.utils.cv_utils import require_cv2
from lora_one_road.utils.image_io import open_image_safe


class OpenCVFallbackPanelDetector:
    name = "opencv-fallback"

    def __init__(self, padding: int = 8) -> None:
        self.padding = padding

    def detect(self, image_path: Path) -> PanelDetectionResult:
        image = open_image_safe(image_path)
        if image is None:
            return PanelDetectionResult(image_path, [], self.name, [], ["could_not_open"])
        try:
            cv = require_cv2()
            array = np.asarray(image.convert("RGB"))
            gray = cv.cvtColor(array, cv.COLOR_RGB2GRAY)
            blurred = cv.GaussianBlur(gray, (3, 3), 0)
            _, binary = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
            kernel = cv.getStructuringElement(cv.MORPH_RECT, (7, 7))
            closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        except Exception as exc:
            return PanelDetectionResult(image_path, [], self.name, [], [str(exc)])

        width, height = image.size
        panels: list[PanelBox] = []
        for contour in contours:
            x, y, w, h = cv.boundingRect(contour)
            x = max(0, x - self.padding)
            y = max(0, y - self.padding)
            w = min(width - x, w + self.padding * 2)
            h = min(height - y, h + self.padding * 2)
            if w <= 0 or h <= 0:
                continue
            panels.append(
                PanelBox(
                    x=int(x),
                    y=int(y),
                    width=int(w),
                    height=int(h),
                    confidence=None,
                    source="opencv_fallback",
                    metadata={"fallback": True},
                )
            )
        panels.sort(key=lambda panel: (panel.y, panel.x))
        return PanelDetectionResult(image_path, panels, self.name, ["opencv fallback panels require review"], [])
