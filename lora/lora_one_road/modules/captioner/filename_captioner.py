from __future__ import annotations

import re
from pathlib import Path

from lora_one_road.modules.captioner.base import BaseCaptioner, CaptionContext, CaptionMode


class FilenameCaptioner(BaseCaptioner):
    mode: CaptionMode = "filename"

    def generate_tags(self, image_path: Path, context: CaptionContext) -> tuple[list[str], list[str]]:
        _ = context
        stem = re.sub(r"[_-]+", " ", image_path.stem)
        stem = re.sub(r"\s+", " ", stem).strip()
        return ([stem] if stem else []), []
