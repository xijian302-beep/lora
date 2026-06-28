from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class PanelBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float | None = None
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PanelDetectionResult:
    source_image: Path
    panels: list[PanelBox]
    backend: str
    warnings: list[str]
    errors: list[str]
    raw_output_path: Path | None = None


class PanelDetector(Protocol):
    name: str

    def detect(self, image_path: Path) -> PanelDetectionResult:
        ...
