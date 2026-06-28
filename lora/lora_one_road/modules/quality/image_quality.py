from __future__ import annotations

from pathlib import Path

from lora_one_road.utils.image_io import open_image_safe
from lora_one_road.utils.image_metrics import blank_ratio, blur_score, edge_density, grayscale_std, white_ratio


def summarize_image_quality(path: Path) -> dict[str, float]:
    image = open_image_safe(path)
    if image is None:
        return {"blank_ratio": 1.0, "white_ratio": 1.0, "blur_score": 0.0, "edge_density": 0.0, "grayscale_std": 0.0}
    return {
        "blank_ratio": blank_ratio(image),
        "white_ratio": white_ratio(image),
        "blur_score": blur_score(image),
        "edge_density": edge_density(image),
        "grayscale_std": grayscale_std(image),
    }
