from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from PIL import Image

from lora_one_road.project import ProjectState
from lora_one_road.utils.file_utils import unique_path
from lora_one_road.utils.image_utils import (
    center_crop_square,
    is_supported_image,
    resize_to_short_side,
    safe_open_image,
)
from lora_one_road.utils.panel_utils import list_supported_images

logger = logging.getLogger(__name__)

CropMode = Literal["copy", "resize", "center_crop"]


@dataclass(frozen=True)
class CropImageResult:
    source_path: str
    output_path: str | None
    file_name: str
    mode: str
    status: str
    original_width: int | None
    original_height: int | None
    output_width: int | None
    output_height: int | None
    aspect_ratio: float | None
    bucket_group: str | None
    warning: str | None = None


@dataclass(frozen=True)
class CropResult:
    prepared_at: str
    mode: str
    target_short_side: int
    center_crop_size: int
    source_stage: str
    total_files: int
    output_count: int
    images: list[CropImageResult]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def bucket_group_for_size(width: int, height: int) -> str:
    ratio = width / height
    if 0.9 <= ratio <= 1.1:
        return "square"
    if ratio < 0.55:
        return "tall_portrait"
    if ratio < 0.9:
        return "portrait"
    if ratio > 1.8:
        return "wide_landscape"
    return "landscape"


def default_short_side(base_model_type: str, train_type: str | None = None) -> int:
    model = base_model_type.lower()
    train = (train_type or "").lower()
    if model == "sdxl":
        return 1024
    if model in {"sd15", "sd1.5", "sd"} and "768" in train:
        return 768
    return 512


def _save_image(image: Image.Image, source_path: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    final_path = destination
    if final_path.exists():
        final_path = unique_path(destination)
    image.save(final_path)
    return final_path


def prepare_dataset_images(
    project: ProjectState,
    mode: CropMode = "copy",
    target_short_side: int | None = None,
    center_crop_size: int | None = None,
) -> CropResult:
    if mode not in {"copy", "resize", "center_crop"}:
        raise ValueError(f"Unsupported prepare mode: {mode}")

    target_short_side = target_short_side or default_short_side(project.base_model_type, project.train_type)
    center_crop_size = center_crop_size or target_short_side
    if center_crop_size not in {512, 768, 1024}:
        raise ValueError("center_crop_size must be one of 512, 768, or 1024")

    accepted_images = list_supported_images(project.project_dir / "dataset_panels_accepted")
    panel_images = list_supported_images(project.project_dir / "dataset_panels")
    if accepted_images:
        source_stage = "panels_accepted"
        source_dir = project.project_dir / "dataset_panels_accepted"
        source_images = accepted_images
    elif panel_images:
        source_stage = "panels"
        source_dir = project.project_dir / "dataset_panels"
        source_images = panel_images
    else:
        source_stage = "clean"
        source_dir = project.project_dir / "dataset_clean"
        source_images = []
    captioned_dir = project.project_dir / "dataset_captioned"
    captioned_dir.mkdir(parents=True, exist_ok=True)

    results: list[CropImageResult] = []
    output_count = 0
    files = source_images if source_images else [path for path in sorted(source_dir.rglob("*")) if path.is_file() and is_supported_image(path)]

    for source_path in files:
        output_path: Path | None = None
        status = "prepared"
        warning: str | None = None
        original_width: int | None = None
        original_height: int | None = None
        output_width: int | None = None
        output_height: int | None = None
        bucket_group: str | None = None
        aspect_ratio: float | None = None

        try:
            image = safe_open_image(source_path)
            if image is None:
                status = "skipped"
                warning = "could_not_open"
            else:
                original_width, original_height = image.size
                processed = image
                if mode == "resize":
                    processed = resize_to_short_side(image, target_short_side)
                elif mode == "center_crop":
                    processed = center_crop_square(image, center_crop_size)

                output_width, output_height = processed.size
                aspect_ratio = round(output_width / output_height, 6) if output_height else None
                bucket_group = bucket_group_for_size(output_width, output_height)
                destination = captioned_dir / source_path.name

                if mode == "copy":
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    output_path = destination
                    if output_path.exists():
                        output_path = unique_path(destination)
                    shutil.copy2(source_path, output_path)
                else:
                    output_path = _save_image(processed, source_path, destination)
                output_count += 1
        except Exception as exc:  # Keep preparing the rest of the dataset.
            logger.exception("Could not prepare image %s: %s", source_path, exc)
            status = "skipped"
            warning = "processing_error"

        results.append(
            CropImageResult(
                source_path=str(source_path.resolve()),
                output_path=str(output_path.resolve()) if output_path else None,
                file_name=source_path.name,
                mode=mode,
                status=status,
                original_width=original_width,
                original_height=original_height,
                output_width=output_width,
                output_height=output_height,
                aspect_ratio=aspect_ratio,
                bucket_group=bucket_group,
                warning=warning,
            )
        )

    report_path = project.project_dir / "report" / "crop_report.json"
    result = CropResult(
        prepared_at=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        target_short_side=target_short_side,
        center_crop_size=center_crop_size,
        source_stage=source_stage,
        total_files=len(files),
        output_count=output_count,
        images=results,
        report_path=report_path,
    )
    report_path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    project.image_count_captioned = output_count
    project.current_stage = "dataset_prepared"
    project.save()
    logger.info("Prepared dataset images mode=%s output_count=%s", mode, output_count)
    return result


def crop_or_bucket_images(
    project: ProjectState | None = None,
    mode: CropMode = "copy",
    target_short_side: int | None = None,
    center_crop_size: int | None = None,
) -> CropResult:
    if project is None:
        raise ValueError("project is required")
    return prepare_dataset_images(
        project,
        mode=mode,
        target_short_side=target_short_side,
        center_crop_size=center_crop_size,
    )
