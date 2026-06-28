from __future__ import annotations

from pathlib import Path
from typing import Any

from lora_one_road.modules.sample_backends.base import SamplingReport


class ComfyUIBackend:
    name = "comfyui"

    def __init__(self, api_url: str | None = None) -> None:
        self.api_url = (api_url or "").strip()

    def generate(self, sample_config: dict[str, Any], output_dir: Path) -> SamplingReport:
        _ = sample_config
        output_dir.mkdir(parents=True, exist_ok=True)
        if not self.api_url:
            return SamplingReport(
                backend=self.name,
                status="failed",
                real_images_generated=False,
                sample_count_planned=0,
                sample_count_generated=0,
                warnings=[],
                errors=["ComfyUI backend selected but api_url is not configured."],
                output_dir=str(output_dir),
            )
        return SamplingReport(
            backend=self.name,
            status="failed",
            real_images_generated=False,
            sample_count_planned=0,
            sample_count_generated=0,
            warnings=[],
            errors=["ComfyUI real sampling is not implemented in this MVP."],
            output_dir=str(output_dir),
        )
