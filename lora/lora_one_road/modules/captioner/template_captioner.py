from __future__ import annotations

from pathlib import Path

from lora_one_road.modules.captioner.base import BaseCaptioner, CaptionContext, CaptionMode


class TemplateCaptioner(BaseCaptioner):
    mode: CaptionMode = "template"
    TEMPLATES = {
        "character": ["person", "looking at viewer"],
        "anime_character": ["1girl", "looking at viewer"],
        "style": ["detailed image"],
        "object": ["object", "simple background"],
    }

    def generate_tags(self, image_path: Path, context: CaptionContext) -> tuple[list[str], list[str]]:
        _ = image_path
        warnings = [] if context.train_type in self.TEMPLATES else [f"unknown_train_type:{context.train_type}"]
        return self.TEMPLATES.get(context.train_type, ["detailed image"]), warnings
