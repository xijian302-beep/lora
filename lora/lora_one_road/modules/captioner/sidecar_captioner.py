from __future__ import annotations

import logging
from pathlib import Path

from lora_one_road.modules.captioner.base import BaseCaptioner, CaptionContext, CaptionMode

logger = logging.getLogger(__name__)


def split_tags(value: str | None) -> list[str]:
    if not value:
        return []
    return [tag.strip() for tag in value.replace("\n", ",").split(",") if tag.strip()]


class SidecarCaptioner(BaseCaptioner):
    mode: CaptionMode = "sidecar"

    def generate_tags(self, image_path: Path, context: CaptionContext) -> tuple[list[str], list[str]]:
        candidates = [
            image_path.with_suffix(".txt"),
            context.project.project_dir / "dataset_clean" / f"{image_path.stem}.txt",
            context.project.project_dir / "input_raw" / f"{image_path.stem}.txt",
        ]
        for candidate in candidates:
            if candidate.exists():
                try:
                    return split_tags(candidate.read_text(encoding="utf-8")), []
                except UnicodeDecodeError:
                    return split_tags(candidate.read_text(encoding="utf-8-sig")), []
                except OSError as exc:
                    logger.warning("Could not read sidecar %s: %s", candidate, exc)
                    return [], [f"sidecar_read_failed:{candidate.name}"]
        return [], ["sidecar_missing"]
