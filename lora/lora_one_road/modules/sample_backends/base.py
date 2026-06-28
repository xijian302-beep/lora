from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class SamplingItem:
    prompt_name: str
    positive: str
    negative: str
    lora: str
    status: str
    output_path: str | None = None
    warning: str | None = None


@dataclass(frozen=True)
class SamplingReport:
    backend: str
    status: str
    real_images_generated: bool
    sample_count_planned: int
    sample_count_generated: int
    warnings: list[str]
    errors: list[str] = field(default_factory=list)
    items: list[SamplingItem] = field(default_factory=list)
    output_dir: str | None = None
    report_path: str | None = None


class SampleBackend(Protocol):
    name: str

    def generate(self, sample_config: dict[str, Any], output_dir: Path) -> SamplingReport:
        ...
