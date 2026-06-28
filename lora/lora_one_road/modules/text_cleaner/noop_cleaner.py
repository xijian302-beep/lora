from __future__ import annotations

from pathlib import Path

from lora_one_road.modules.text_cleaner.base import TextCleanResult
from lora_one_road.utils.file_utils import copy_file_unique


class NoopCleaner:
    name = "none"

    def __init__(self, copy: bool = True) -> None:
        self.copy = copy

    def clean(self, image_path: Path, output_dir: Path, mask_dir: Path | None = None) -> TextCleanResult:
        _ = mask_dir
        output_image = copy_file_unique(image_path, output_dir / image_path.name) if self.copy else image_path
        return TextCleanResult(
            input_image=image_path,
            output_image=output_image,
            mask_image=None,
            backend=self.name,
            cleaned=False,
            warnings=["text cleaner disabled; quality gate must review text-heavy panels"],
            errors=[],
            metadata={"noop": True},
        )
