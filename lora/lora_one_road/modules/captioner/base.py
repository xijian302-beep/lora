from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lora_one_road.project import ProjectState

CaptionMode = Literal["template", "filename", "sidecar", "wd14"]


@dataclass(frozen=True)
class CaptionContext:
    project: ProjectState
    trigger_word: str
    train_type: str


class BaseCaptioner(ABC):
    mode: CaptionMode

    @abstractmethod
    def generate_tags(self, image_path: Path, context: CaptionContext) -> tuple[list[str], list[str]]:
        ...
