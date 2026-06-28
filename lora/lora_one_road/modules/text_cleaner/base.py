from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class TextCleanResult:
    input_image: Path
    output_image: Path | None
    mask_image: Path | None
    backend: str
    cleaned: bool
    warnings: list[str]
    errors: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


class TextCleaner(Protocol):
    name: str

    def clean(self, image_path: Path, output_dir: Path, mask_dir: Path | None = None) -> TextCleanResult:
        ...
