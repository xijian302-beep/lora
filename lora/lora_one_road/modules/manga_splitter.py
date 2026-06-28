from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - depends on environment
    cv2 = None  # type: ignore[assignment]

from lora_one_road.project import ProjectState, default_panel_rejected_counts
from lora_one_road.utils.file_utils import unique_path
from lora_one_road.utils.image_utils import safe_open_image
from lora_one_road.utils.panel_utils import clamp_bbox, image_blank_ratio, is_blank_image, list_supported_images

logger = logging.getLogger(__name__)

SplitMode = Literal["panel", "strip", "tile", "none"]
InputStage = Literal["clean", "raw"]


@dataclass(frozen=True)
class PanelRecord:
    output_image: str | None
    bbox: list[int]
    width: int
    height: int
    area_ratio: float
    blank_ratio: float
    status: str
    reject_reason: str | None


@dataclass(frozen=True)
class PanelSourceItem:
    source_image: str
    status: str
    detected_count: int
    accepted_count: int
    rejected_count: int
    fallback_used: bool
    error: str | None
    panels: list[PanelRecord]


@dataclass(frozen=True)
class PanelSplitResult:
    project: str
    mode: str
    total_source_images: int
    total_panels_detected: int
    total_panels_accepted: int
    total_panels_rejected: int
    fallback_used_count: int
    items: list[PanelSourceItem]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def _source_dir(project: ProjectState, input_stage: InputStage) -> Path:
    if input_stage == "raw":
        return project.project_dir / "input_raw"
    if input_stage == "clean":
        return project.project_dir / "dataset_clean"
    raise ValueError(f"Unsupported input stage: {input_stage}")


def _target_name(source_path: Path, index: int) -> str:
    return f"{source_path.stem}_panel_{index:04d}.png"


def _save_crop(image: Image.Image, bbox: tuple[int, int, int, int], output_dir: Path, file_name: str) -> Path:
    x, y, width, height = bbox
    crop = image.crop((x, y, x + width, y + height))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = unique_path(output_dir / file_name)
    crop.save(output_path)
    return output_path


def _record_for_crop(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    page_area: int,
    output_image: str | None,
    status: str,
    reject_reason: str | None,
) -> PanelRecord:
    x, y, width, height = bbox
    crop = image.crop((x, y, x + width, y + height))
    return PanelRecord(
        output_image=output_image,
        bbox=[x, y, width, height],
        width=width,
        height=height,
        area_ratio=round((width * height) / page_area, 6) if page_area else 0.0,
        blank_ratio=round(image_blank_ratio(crop), 6),
        status=status,
        reject_reason=reject_reason,
    )


def _reject_crop(
    project: ProjectState,
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    source_path: Path,
    reject_reason: str,
    reject_index: int,
) -> str | None:
    try:
        rejected_dir = project.project_dir / "rejected" / reject_reason
        file_name = f"{source_path.stem}_{reject_reason}_{reject_index:04d}.png"
        return _save_crop(image, bbox, rejected_dir, file_name).name
    except Exception as exc:
        logger.warning("Could not save rejected panel %s from %s: %s", reject_reason, source_path, exc)
        return None


def _reject_reason_for_bbox(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    page_area: int,
    min_panel_area_ratio: float,
    max_panel_area_ratio: float,
    min_short_side: int,
) -> str | None:
    x, y, width, height = bbox
    _ = x, y
    if min(width, height) < min_short_side:
        return "panel_too_small"
    area_ratio = (width * height) / page_area if page_area else 0.0
    if area_ratio < min_panel_area_ratio:
        return "panel_too_small"
    if area_ratio > max_panel_area_ratio:
        return "panel_bad_aspect"
    aspect_ratio = width / height if height else 999.0
    if aspect_ratio < 0.12 or aspect_ratio > 8.0:
        return "panel_bad_aspect"
    crop = image.crop((x, y, x + width, y + height))
    if is_blank_image(crop):
        return "panel_blank"
    return None


def _sort_bboxes_reading_order(bboxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    return sorted(bboxes, key=lambda bbox: (bbox[1], bbox[0]))


def _detect_panel_bboxes(image: Image.Image, padding: int) -> list[tuple[int, int, int, int]]:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for panel mode. Install opencv-python.")

    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_width, image_height = image.size
    bboxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        padded = clamp_bbox(
            x - padding,
            y - padding,
            width + padding * 2,
            height + padding * 2,
            image_width,
            image_height,
        )
        if padded[2] <= 0 or padded[3] <= 0:
            continue
        bboxes.append(padded)
    return _sort_bboxes_reading_order(bboxes)


def _strip_bboxes(image: Image.Image, target_height: int, overlap: int) -> list[tuple[int, int, int, int]]:
    width, height = image.size
    if height / max(width, 1) <= 2.5:
        return [(0, 0, width, height)]

    step = max(1, target_height - overlap)
    bboxes: list[tuple[int, int, int, int]] = []
    y = 0
    while y < height:
        bottom = min(height, y + target_height)
        if bottom - y < target_height * 0.35 and bboxes:
            previous_x, previous_y, previous_width, _ = bboxes[-1]
            bboxes[-1] = (previous_x, previous_y, previous_width, height - previous_y)
            break
        bboxes.append((0, y, width, bottom - y))
        if bottom == height:
            break
        y += step
    return bboxes


def _axis_positions(size: int, tile_size: int, overlap: int) -> list[int]:
    if size <= tile_size:
        return [0]
    step = max(1, tile_size - overlap)
    positions = list(range(0, max(1, size - tile_size + 1), step))
    last = size - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def _tile_bboxes(image: Image.Image, tile_width: int, tile_height: int, overlap: int) -> list[tuple[int, int, int, int]]:
    width, height = image.size
    xs = _axis_positions(width, tile_width, overlap)
    ys = _axis_positions(height, tile_height, overlap)
    return [(x, y, min(tile_width, width - x), min(tile_height, height - y)) for y in ys for x in xs]


def _process_bboxes(
    project: ProjectState,
    image: Image.Image,
    source_path: Path,
    bboxes: list[tuple[int, int, int, int]],
    min_panel_area_ratio: float,
    max_panel_area_ratio: float,
    min_short_side: int,
) -> tuple[list[PanelRecord], int, int]:
    output_dir = project.project_dir / "dataset_panels"
    page_area = image.size[0] * image.size[1]
    records: list[PanelRecord] = []
    accepted_count = 0
    rejected_count = 0
    reject_index = 1

    for bbox in bboxes:
        reject_reason = _reject_reason_for_bbox(
            image,
            bbox,
            page_area,
            min_panel_area_ratio=min_panel_area_ratio,
            max_panel_area_ratio=max_panel_area_ratio,
            min_short_side=min_short_side,
        )
        if reject_reason is not None:
            rejected_count += 1
            _reject_crop(project, image, bbox, source_path, reject_reason, reject_index)
            reject_index += 1
            records.append(_record_for_crop(image, bbox, page_area, None, "rejected", reject_reason))
            continue

        accepted_count += 1
        output_path = _save_crop(image, bbox, output_dir, _target_name(source_path, accepted_count))
        records.append(_record_for_crop(image, bbox, page_area, output_path.name, "accepted", None))
    return records, accepted_count, rejected_count


def split_project_panels(
    project: ProjectState,
    mode: SplitMode = "panel",
    input_stage: InputStage = "clean",
    min_panel_area_ratio: float = 0.03,
    max_panel_area_ratio: float = 0.95,
    min_short_side: int = 256,
    padding: int = 8,
    target_height: int = 1024,
    tile_width: int = 1024,
    tile_height: int = 1024,
    overlap: int = 128,
    fallback_to_tile: bool = True,
) -> PanelSplitResult:
    if mode not in {"panel", "strip", "tile", "none"}:
        raise ValueError(f"Unsupported split mode: {mode}")
    if input_stage not in {"clean", "raw"}:
        raise ValueError(f"Unsupported input stage: {input_stage}")

    output_dir = project.project_dir / "dataset_panels"
    output_dir.mkdir(parents=True, exist_ok=True)
    source_images = list_supported_images(_source_dir(project, input_stage))
    items: list[PanelSourceItem] = []
    total_detected = 0
    total_accepted = 0
    total_rejected = 0
    fallback_used_count = 0
    rejected_counts = default_panel_rejected_counts()

    for source_path in source_images:
        image = safe_open_image(source_path)
        if image is None:
            rejected_counts["panel_detection_failed"] += 1
            total_rejected += 1
            items.append(
                PanelSourceItem(
                    source_image=source_path.name,
                    status="error",
                    detected_count=0,
                    accepted_count=0,
                    rejected_count=1,
                    fallback_used=False,
                    error="could_not_open",
                    panels=[],
                )
            )
            continue

        try:
            fallback_used = False
            if mode == "none":
                bboxes = [(0, 0, image.size[0], image.size[1])]
            elif mode == "strip":
                bboxes = _strip_bboxes(image, target_height=target_height, overlap=overlap)
            elif mode == "tile":
                bboxes = _tile_bboxes(image, tile_width=tile_width, tile_height=tile_height, overlap=overlap)
            else:
                bboxes = _detect_panel_bboxes(image, padding=padding)

            records, accepted_count, rejected_count = _process_bboxes(
                project,
                image,
                source_path,
                bboxes,
                min_panel_area_ratio=min_panel_area_ratio,
                max_panel_area_ratio=max_panel_area_ratio,
                min_short_side=min_short_side,
            )

            if mode == "panel" and accepted_count == 0 and fallback_to_tile:
                fallback_used = True
                fallback_used_count += 1
                tile_bboxes = _tile_bboxes(image, tile_width=tile_width, tile_height=tile_height, overlap=overlap)
                records, accepted_count, rejected_count = _process_bboxes(
                    project,
                    image,
                    source_path,
                    tile_bboxes,
                    min_panel_area_ratio=min_panel_area_ratio,
                    max_panel_area_ratio=1.0,
                    min_short_side=min_short_side,
                )

            for record in records:
                if record.status == "rejected" and record.reject_reason in rejected_counts:
                    rejected_counts[record.reject_reason] += 1
            status = "ok" if accepted_count else "failed"
            if fallback_used:
                status = "fallback_to_tile"
            items.append(
                PanelSourceItem(
                    source_image=source_path.name,
                    status=status,
                    detected_count=len(bboxes),
                    accepted_count=accepted_count,
                    rejected_count=rejected_count,
                    fallback_used=fallback_used,
                    error=None,
                    panels=records,
                )
            )
            total_detected += len(bboxes)
            total_accepted += accepted_count
            total_rejected += rejected_count
        except Exception as exc:
            logger.exception("Panel split failed for %s: %s", source_path, exc)
            rejected_counts["panel_detection_failed"] += 1
            total_rejected += 1
            items.append(
                PanelSourceItem(
                    source_image=source_path.name,
                    status="error",
                    detected_count=0,
                    accepted_count=0,
                    rejected_count=1,
                    fallback_used=False,
                    error=str(exc),
                    panels=[],
                )
            )

    report_path = project.project_dir / "report" / "panel_split_report.json"
    result = PanelSplitResult(
        project=project.project_name,
        mode=mode,
        total_source_images=len(source_images),
        total_panels_detected=total_detected,
        total_panels_accepted=total_accepted,
        total_panels_rejected=total_rejected,
        fallback_used_count=fallback_used_count,
        items=items,
        report_path=report_path,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    project.panel_split_enabled = mode != "none"
    project.panel_split_mode = mode
    project.image_count_panels = total_accepted
    project.panel_rejected_counts = rejected_counts
    project.panel_split_report_path = "report/panel_split_report.json"
    project.current_stage = "panels_split"
    project.save()
    logger.info("Split panels mode=%s source_images=%s accepted=%s", mode, len(source_images), total_accepted)
    return result
