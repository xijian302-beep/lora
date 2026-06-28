from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from lora_one_road.utils.image_io import open_image_safe
from lora_one_road.utils.image_metrics import black_ratio, blank_ratio, blur_score, edge_density, white_ratio

Decision = Literal["accepted", "needs_review", "rejected"]


@dataclass(frozen=True)
class PanelQualityResult:
    image_path: Path
    decision: Decision
    quality_score: float
    reject_reason: str | None
    metrics: dict[str, float]
    metadata: dict[str, object] = field(default_factory=dict)


class PanelQualityScorer:
    def __init__(self, quality: str = "strict") -> None:
        self.quality = quality
        self.min_short_side = 384 if quality == "strict" else 256
        self.blank_threshold = 0.65 if quality == "strict" else 0.85

    def score(
        self,
        image_path: Path,
        is_opencv_fallback: bool = False,
        cleaner_backend: str = "none",
        cleaner_failed: bool = False,
        panel_confidence: float | None = None,
        text_mask_ratio: float | None = None,
    ) -> PanelQualityResult:
        image = open_image_safe(image_path)
        if image is None:
            return PanelQualityResult(image_path, "rejected", 0.0, "could_not_open", {}, {})

        width, height = image.size
        aspect_ratio = width / max(1, height)
        metrics = {
            "min_short_side": float(min(width, height)),
            "blank_ratio": blank_ratio(image),
            "white_ratio": white_ratio(image),
            "black_ratio": black_ratio(image),
            "blur_score": blur_score(image),
            "edge_density": edge_density(image),
            "aspect_ratio": aspect_ratio,
            "text_mask_ratio": float(text_mask_ratio or 0.0),
            "panel_confidence": float(panel_confidence or 0.0),
        }

        quality_score = max(0.0, min(1.0, 1.0 - metrics["blank_ratio"] + min(metrics["edge_density"], 0.2)))
        metadata = {
            "is_opencv_fallback": is_opencv_fallback,
            "cleaner_backend": cleaner_backend,
            "cleaner_failed": cleaner_failed,
            "panel_confidence": panel_confidence,
        }

        if metrics["min_short_side"] < self.min_short_side:
            return PanelQualityResult(image_path, "rejected", quality_score, "panel_too_small", metrics, metadata)
        if metrics["blank_ratio"] > self.blank_threshold:
            return PanelQualityResult(image_path, "rejected", quality_score, "panel_blank", metrics, metadata)
        if text_mask_ratio is not None and text_mask_ratio > 0.08:
            return PanelQualityResult(image_path, "rejected", quality_score, "text_heavy", metrics, metadata)
        if aspect_ratio > 3.5 or aspect_ratio < 0.28:
            return PanelQualityResult(image_path, "needs_review", quality_score, "bad_aspect", metrics, metadata)
        if is_opencv_fallback:
            return PanelQualityResult(image_path, "needs_review", quality_score, "opencv_fallback", metrics, metadata)
        if cleaner_failed:
            return PanelQualityResult(image_path, "needs_review", quality_score, "cleaner_failed", metrics, metadata)
        if text_mask_ratio is not None and text_mask_ratio > 0.03:
            return PanelQualityResult(image_path, "needs_review", quality_score, "text_mask_review", metrics, metadata)
        if quality_score < 0.60:
            return PanelQualityResult(image_path, "rejected", quality_score, "low_quality", metrics, metadata)
        return PanelQualityResult(image_path, "accepted", quality_score, None, metrics, metadata)
