from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from lora_one_road.project import ProjectState
from lora_one_road.utils.file_utils import copy_file_unique
from lora_one_road.utils.image_utils import (
    calculate_blur_score,
    is_solid_color,
    is_supported_image,
    safe_open_image,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleanedImageResult:
    source_path: str
    output_path: str | None
    file_name: str
    status: str
    reason: str | None
    width: int | None
    height: int | None
    short_side: int | None
    blur_score: float | None


@dataclass(frozen=True)
class CleanResult:
    cleaned_at: str
    min_short_side: int
    blur_threshold: float
    total_files: int
    accepted_count: int
    rejected_counts: dict[str, int]
    images: list[CleanedImageResult]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def _reject(project: ProjectState, source_path: Path, category: str) -> Path | None:
    try:
        return copy_file_unique(source_path, project.project_dir / "rejected" / category / source_path.name)
    except OSError as exc:
        logger.exception("Could not copy rejected file %s to %s: %s", source_path, category, exc)
        return None


def _accept(project: ProjectState, source_path: Path) -> Path | None:
    try:
        return copy_file_unique(source_path, project.project_dir / "dataset_clean" / source_path.name)
    except OSError as exc:
        logger.exception("Could not copy accepted file %s: %s", source_path, exc)
        return None


def clean_project_images(
    project: ProjectState,
    min_short_side: int = 512,
    blur_threshold: float = 80.0,
) -> CleanResult:
    raw_dir = project.project_dir / "input_raw"
    clean_dir = project.project_dir / "dataset_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    results: list[CleanedImageResult] = []
    rejected_counts = {
        "corrupted": 0,
        "too_small": 0,
        "blurry": 0,
        "duplicate": project.rejected_counts.get("duplicate", 0),
        "unsupported": 0,
    }
    accepted_count = 0
    files = [path for path in sorted(raw_dir.rglob("*")) if path.is_file()]

    for source_path in files:
        status = "accepted"
        reason: str | None = None
        output_path: Path | None = None
        width: int | None = None
        height: int | None = None
        short_side: int | None = None
        blur_score: float | None = None

        try:
            if not is_supported_image(source_path):
                status = "rejected"
                reason = "unsupported"
                rejected_counts["unsupported"] += 1
                output_path = _reject(project, source_path, "unsupported")
            else:
                image = safe_open_image(source_path)
                if image is None:
                    status = "rejected"
                    reason = "corrupted"
                    rejected_counts["corrupted"] += 1
                    output_path = _reject(project, source_path, "corrupted")
                else:
                    width, height = image.size
                    short_side = min(width, height)
                    if short_side < min_short_side:
                        status = "rejected"
                        reason = "too_small"
                        rejected_counts["too_small"] += 1
                        output_path = _reject(project, source_path, "too_small")
                    elif is_solid_color(image):
                        status = "rejected"
                        reason = "solid_color"
                        rejected_counts["corrupted"] += 1
                        output_path = _reject(project, source_path, "corrupted")
                    else:
                        blur_score = calculate_blur_score(image)
                        if blur_score < blur_threshold:
                            status = "rejected"
                            reason = "blurry"
                            rejected_counts["blurry"] += 1
                            output_path = _reject(project, source_path, "blurry")
                        else:
                            output_path = _accept(project, source_path)
                            if output_path is not None:
                                accepted_count += 1
                            else:
                                status = "rejected"
                                reason = "copy_failed"
                                rejected_counts["corrupted"] += 1
        except Exception as exc:  # Keep the batch moving and preserve diagnostics.
            logger.exception("Unexpected error while cleaning %s: %s", source_path, exc)
            status = "rejected"
            reason = "processing_error"
            rejected_counts["corrupted"] += 1
            output_path = _reject(project, source_path, "corrupted")

        results.append(
            CleanedImageResult(
                source_path=str(source_path.resolve()),
                output_path=str(output_path.resolve()) if output_path else None,
                file_name=source_path.name,
                status=status,
                reason=reason,
                width=width,
                height=height,
                short_side=short_side,
                blur_score=round(blur_score, 6) if blur_score is not None else None,
            )
        )

    report_path = project.project_dir / "report" / "clean_report.json"
    result = CleanResult(
        cleaned_at=datetime.now(timezone.utc).isoformat(),
        min_short_side=min_short_side,
        blur_threshold=blur_threshold,
        total_files=len(files),
        accepted_count=accepted_count,
        rejected_counts=rejected_counts,
        images=results,
        report_path=report_path,
    )
    report_path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    project.image_count_clean = accepted_count
    project.rejected_counts.update(rejected_counts)
    project.current_stage = "cleaned"
    project.save()

    logger.info("Cleaned raw images accepted=%s rejected=%s", accepted_count, rejected_counts)
    return result


def clean_images(
    project: ProjectState | None = None,
    min_short_side: int = 512,
    blur_threshold: float = 80.0,
) -> CleanResult:
    if project is None:
        raise ValueError("project is required")
    return clean_project_images(project, min_short_side=min_short_side, blur_threshold=blur_threshold)
