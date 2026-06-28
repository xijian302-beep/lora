from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIRS = [
    "input_raw",
    "dataset_clean",
    "dataset_panels",
    "dataset_panels_raw",
    "dataset_panels_cleaned",
    "dataset_panels_accepted",
    "dataset_panels_needs_review",
    "dataset_captioned",
    "rejected",
    "rejected/corrupted",
    "rejected/too_small",
    "rejected/blurry",
    "rejected/duplicate",
    "rejected/unsupported",
    "rejected/panel_too_small",
    "rejected/panel_blank",
    "rejected/panel_bad_aspect",
    "rejected/panel_detection_failed",
    "rejected/low_quality",
    "rejected/text_heavy",
    "train_config",
    "logs",
    "samples",
    "output_lora",
    "report",
]


@dataclass
class ProjectState:
    project_name: str
    input_dir: str
    output_dir: str
    created_at: str
    train_type: str = "lora"
    base_model_type: str = "sdxl"
    trigger_word: str = ""
    image_count_raw: int = 0
    image_count_clean: int = 0
    image_count_panels: int = 0
    image_count_captioned: int = 0
    rejected_counts: dict[str, int] = field(default_factory=dict)
    panel_split_enabled: bool = False
    panel_split_mode: str = ""
    panel_rejected_counts: dict[str, int] = field(default_factory=dict)
    panel_split_report_path: str = ""
    manga_pipeline_enabled: bool = False
    panel_detector: str = ""
    text_cleaner: str = ""
    captioner: str = ""
    image_count_pages: int = 0
    image_count_panels_raw: int = 0
    image_count_panels_cleaned: int = 0
    image_count_panels_accepted: int = 0
    image_count_panels_needs_review: int = 0
    fallback_panel_count: int = 0
    external_tools: dict[str, Any] = field(default_factory=dict)
    current_stage: str = "created"
    generated_config_path: str = ""
    last_train_command: str = ""
    project_dir: Path = field(default=Path("."), repr=False, compare=False)

    @property
    def project_file(self) -> Path:
        return self.project_dir / "project.json"

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("project_dir", None)
        return data

    def save(self) -> None:
        self.project_file.write_text(
            json.dumps(self.to_json_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def ensure_project_dirs(project_dir: Path) -> None:
    for directory_name in PROJECT_DIRS:
        (project_dir / directory_name).mkdir(parents=True, exist_ok=True)


def default_rejected_counts() -> dict[str, int]:
    return {
        "corrupted": 0,
        "too_small": 0,
        "blurry": 0,
        "duplicate": 0,
        "unsupported": 0,
    }


def default_panel_rejected_counts() -> dict[str, int]:
    return {
        "panel_too_small": 0,
        "panel_blank": 0,
        "panel_bad_aspect": 0,
        "panel_detection_failed": 0,
    }


def create_project(
    project_name: str,
    input_dir: Path,
    output_dir: Path,
    train_type: str = "lora",
    base_model_type: str = "sdxl",
) -> ProjectState:
    if not project_name.strip():
        raise ValueError("project_name cannot be empty")
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    project_dir = output_dir / project_name
    ensure_project_dirs(project_dir)

    state = ProjectState(
        project_name=project_name,
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        created_at=datetime.now(timezone.utc).isoformat(),
        train_type=train_type,
        base_model_type=base_model_type,
        rejected_counts=default_rejected_counts(),
        panel_rejected_counts=default_panel_rejected_counts(),
        project_dir=project_dir,
    )
    state.save()
    return state


def load_project(project_dir: Path) -> ProjectState:
    project_path = project_dir.expanduser().resolve()
    project_file = project_path / "project.json"
    if not project_file.exists():
        raise FileNotFoundError(f"project.json not found: {project_file}")

    data = json.loads(project_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid project.json root: {project_file}")
    rejected_counts = default_rejected_counts()
    rejected_counts.update(data.get("rejected_counts", {}))
    data["rejected_counts"] = rejected_counts
    panel_rejected_counts = default_panel_rejected_counts()
    panel_rejected_counts.update(data.get("panel_rejected_counts", {}))
    data["panel_rejected_counts"] = panel_rejected_counts
    data.setdefault("panel_split_enabled", False)
    data.setdefault("panel_split_mode", "")
    data.setdefault("image_count_panels", 0)
    data.setdefault("panel_split_report_path", "")
    data.setdefault("manga_pipeline_enabled", False)
    data.setdefault("panel_detector", "")
    data.setdefault("text_cleaner", "")
    data.setdefault("captioner", "")
    data.setdefault("image_count_pages", 0)
    data.setdefault("image_count_panels_raw", 0)
    data.setdefault("image_count_panels_cleaned", 0)
    data.setdefault("image_count_panels_accepted", 0)
    data.setdefault("image_count_panels_needs_review", 0)
    data.setdefault("fallback_panel_count", 0)
    data.setdefault("external_tools", {})
    data.setdefault("image_count_captioned", 0)
    data["project_dir"] = project_path
    ensure_project_dirs(project_path)
    return ProjectState(**data)
