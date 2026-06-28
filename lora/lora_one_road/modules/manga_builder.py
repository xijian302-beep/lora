from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from lora_one_road.modules.captioner import caption_project_images
from lora_one_road.modules.panel_detector import MagiAdapter, OpenCVFallbackPanelDetector, PanelBox, PanelDetectionResult
from lora_one_road.modules.quality.panel_quality import PanelQualityResult, PanelQualityScorer
from lora_one_road.modules.text_cleaner import NoopCleaner, PanelCleanerAdapter, TextCleanResult
from lora_one_road.project import ProjectState
from lora_one_road.utils.contact_sheet_utils import generate_contact_sheet
from lora_one_road.utils.file_utils import unique_path
from lora_one_road.utils.hash_utils import find_near_duplicates
from lora_one_road.utils.image_io import crop_by_bbox, open_image_safe, save_image_safe
from lora_one_road.utils.panel_utils import list_supported_images

logger = logging.getLogger(__name__)

PanelDetectorName = Literal["magi", "opencv-fallback", "none"]
TextCleanerName = Literal["panelcleaner", "none"]
MangaCaptionerName = Literal["wd14", "template", "filename", "sidecar"]
QualityMode = Literal["strict", "balanced", "loose"]


@dataclass(frozen=True)
class MangaBuildResult:
    project: str
    dry_run: bool
    panel_detector: str
    text_cleaner: str
    captioner: str
    quality: str
    image_count_pages: int
    image_count_panels_raw: int
    image_count_panels_cleaned: int
    image_count_panels_accepted: int
    image_count_panels_needs_review: int
    fallback_panel_count: int
    reports: dict[str, str]
    warnings: list[str]
    errors: list[str]


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _panel_detector(
    name: PanelDetectorName,
    project: ProjectState,
    dry_run: bool,
    allow_fallback: bool,
) -> tuple[object | None, list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []
    if name == "none":
        return None, warnings, errors
    if name == "opencv-fallback":
        return OpenCVFallbackPanelDetector(), warnings, errors
    adapter = MagiAdapter(project.external_tools.get("magi", {}), dry_run=dry_run, output_dir=project.project_dir / "report" / "magi_outputs")
    if dry_run:
        warnings.append("dry-run: Magi commands will be planned but not executed")
    elif not adapter._tool_paths_exist():
        if allow_fallback:
            warnings.append("Magi not configured; using OpenCV fallback")
            return OpenCVFallbackPanelDetector(), warnings, errors
        errors.append("Magi not configured and fallback is not allowed")
    return adapter, warnings, errors


def _detect_pages(
    project: ProjectState,
    pages: list[Path],
    detector_name: PanelDetectorName,
    dry_run: bool,
    allow_fallback: bool,
) -> tuple[list[PanelDetectionResult], list[str], list[str]]:
    detector, warnings, errors = _panel_detector(detector_name, project, dry_run, allow_fallback)
    results: list[PanelDetectionResult] = []
    if dry_run:
        return results, warnings, errors
    if detector is not None and hasattr(detector, "detect_batch"):
        batch_results = detector.detect_batch(pages)  # type: ignore[attr-defined]
        for result in batch_results:
            if result.errors:
                errors.extend([f"{result.source_image.name}: {error}" for error in result.errors])
        return batch_results, warnings, errors
    for page in pages:
        if detector is None:
            image = open_image_safe(page)
            if image is None:
                results.append(PanelDetectionResult(page, [], "none", [], ["could_not_open"]))
                continue
            width, height = image.size
            results.append(PanelDetectionResult(page, [PanelBox(0, 0, width, height, 1.0, "none", {})], "none", [], []))
        else:
            result = detector.detect(page)  # type: ignore[attr-defined]
            if result.errors:
                errors.extend([f"{page.name}: {error}" for error in result.errors])
            results.append(result)
    return results, warnings, errors


def _save_raw_panels(project: ProjectState, detections: list[PanelDetectionResult]) -> list[tuple[Path, PanelBox]]:
    output_dir = project.project_dir / "dataset_panels_raw"
    saved: list[tuple[Path, PanelBox]] = []
    for detection in detections:
        image = open_image_safe(detection.source_image)
        if image is None:
            continue
        for index, box in enumerate(detection.panels, start=1):
            crop = crop_by_bbox(image, (box.x, box.y, box.width, box.height))
            output_path = unique_path(output_dir / f"{detection.source_image.stem}_panel_{index:04d}.png")
            save_image_safe(crop, output_path)
            saved.append((output_path, box))
    return saved


def _clean_panels(
    project: ProjectState,
    raw_panels: list[tuple[Path, PanelBox]],
    cleaner_name: TextCleanerName,
    dry_run: bool,
) -> list[tuple[Path, PanelBox, TextCleanResult]]:
    output_dir = project.project_dir / "dataset_panels_cleaned"
    mask_dir = project.project_dir / "report" / "text_masks"
    cleaner = NoopCleaner() if cleaner_name == "none" else PanelCleanerAdapter(project.external_tools.get("panelcleaner", {}), dry_run=dry_run)
    if hasattr(cleaner, "clean_batch"):
        panel_paths = [path for path, _ in raw_panels]
        batch_results = cleaner.clean_batch(panel_paths, output_dir, mask_dir)  # type: ignore[attr-defined]
        result_by_path = {result.input_image: result for result in batch_results}
        return [
            (result_by_path.get(path).output_image or path, box, result_by_path.get(path) or TextCleanResult(path, path, None, cleaner.name, False, [], ["missing batch result"]))
            for path, box in raw_panels
        ]
    cleaned: list[tuple[Path, PanelBox, TextCleanResult]] = []
    for path, box in raw_panels:
        result = cleaner.clean(path, output_dir, mask_dir)
        if result.output_image is not None:
            cleaned.append((result.output_image, box, result))
        else:
            cleaned.append((path, box, result))
    return cleaned


def _quality_gate(
    project: ProjectState,
    cleaned_panels: list[tuple[Path, PanelBox, TextCleanResult]],
    quality: QualityMode,
) -> list[dict[str, object]]:
    scorer = PanelQualityScorer(quality)
    rows: list[dict[str, object]] = []
    for path, box, clean_result in cleaned_panels:
        is_fallback = bool(box.metadata.get("fallback")) or box.source == "opencv_fallback"
        result = scorer.score(
            path,
            is_opencv_fallback=is_fallback,
            cleaner_backend=clean_result.backend,
            cleaner_failed=bool(clean_result.errors),
            panel_confidence=box.confidence,
        )
        if result.decision == "accepted":
            target_dir = project.project_dir / "dataset_panels_accepted"
        elif result.decision == "needs_review":
            target_dir = project.project_dir / "dataset_panels_needs_review"
        else:
            target_dir = project.project_dir / "rejected" / str(result.reject_reason or "low_quality")
        target_path = unique_path(target_dir / path.name)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target_path)
        rows.append(
            {
                "source_image": str(path),
                "output_image": str(target_path),
                "detector_backend": box.source,
                "cleaner_backend": clean_result.backend,
                "decision": result.decision,
                "quality_score": result.quality_score,
                "reject_reason": result.reject_reason,
                "metrics": result.metrics,
                "metadata": result.metadata,
            }
        )
    return rows


def _dedupe_accepted(project: ProjectState) -> int:
    accepted = list_supported_images(project.project_dir / "dataset_panels_accepted")
    duplicates = find_near_duplicates(accepted, threshold=6)
    removed = 0
    for duplicate, _, _ in duplicates:
        duplicate.unlink(missing_ok=True)
        removed += 1
    return removed


def _make_contact_sheets(project: ProjectState, quality_rows: list[dict[str, object]]) -> dict[str, str]:
    output_dir = project.project_dir / "report" / "contact_sheets"
    paths: dict[str, str] = {}
    for decision in ["accepted", "needs_review", "rejected"]:
        rows = [row for row in quality_rows if row["decision"] == decision]
        items = [(Path(str(row["output_image"])), row) for row in rows[:80]]
        sheet = generate_contact_sheet(items, output_dir / f"{decision}_sheet_001.jpg")
        paths[decision] = str(sheet)
    return paths


def manga_build_dataset(
    project: ProjectState,
    panel_detector: PanelDetectorName = "magi",
    allow_panel_fallback: bool = False,
    text_cleaner: TextCleanerName = "panelcleaner",
    captioner: MangaCaptionerName = "wd14",
    quality: QualityMode = "strict",
    dry_run: bool = True,
    generate_contact_sheet: bool = True,
) -> MangaBuildResult:
    report_dir = project.project_dir / "report"
    pages = list_supported_images(project.project_dir / "dataset_clean")
    warnings: list[str] = []
    errors: list[str] = []
    plan = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "panel_detector": panel_detector,
        "allow_panel_fallback": allow_panel_fallback,
        "text_cleaner": text_cleaner,
        "captioner": captioner,
        "quality": quality,
        "source_dir": str(project.project_dir / "dataset_clean"),
        "page_count": len(pages),
    }
    plan_path = report_dir / "manga_build_plan.json"
    _write_json(plan_path, plan)

    if dry_run:
        project.manga_pipeline_enabled = True
        project.panel_detector = panel_detector
        project.text_cleaner = text_cleaner
        project.captioner = captioner
        project.image_count_pages = len(pages)
        project.current_stage = "manga_plan_generated"
        project.save()
        reports = {"manga_build_plan": str(plan_path)}
        return MangaBuildResult(project.project_name, True, panel_detector, text_cleaner, captioner, quality, len(pages), 0, 0, 0, 0, 0, reports, warnings, errors)

    detections, detector_warnings, detector_errors = _detect_pages(project, pages, panel_detector, dry_run, allow_panel_fallback)
    warnings.extend(detector_warnings)
    errors.extend(detector_errors)
    if errors:
        error_report_path = report_dir / "manga_build_error_report.json"
        _write_json(
            error_report_path,
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "stage": "manga-build-dataset",
                "errors": errors,
                "warnings": warnings,
                "panel_detector": panel_detector,
                "text_cleaner": text_cleaner,
                "captioner": captioner,
                "dry_run": dry_run,
            },
        )
        project.manga_pipeline_enabled = True
        project.panel_detector = panel_detector
        project.text_cleaner = text_cleaner
        project.captioner = captioner
        project.image_count_pages = len(pages)
        project.current_stage = "manga_build_failed"
        project.save()
        return MangaBuildResult(
            project.project_name,
            False,
            panel_detector,
            text_cleaner,
            captioner,
            quality,
            len(pages),
            0,
            0,
            0,
            0,
            0,
            {"manga_build_plan": str(plan_path), "error_report": str(error_report_path)},
            warnings,
            errors,
        )
    raw_panels = _save_raw_panels(project, detections)
    cleaned = _clean_panels(project, raw_panels, text_cleaner, dry_run=False)
    quality_rows = _quality_gate(project, cleaned, quality)
    removed_duplicates = _dedupe_accepted(project)
    if removed_duplicates:
        warnings.append(f"removed {removed_duplicates} duplicate accepted panels")

    contact_sheets = _make_contact_sheets(project, quality_rows) if generate_contact_sheet else {}
    accepted = list_supported_images(project.project_dir / "dataset_panels_accepted")
    needs_review = list_supported_images(project.project_dir / "dataset_panels_needs_review")
    fallback_count = sum(1 for _, box in raw_panels if box.source == "opencv_fallback" or box.metadata.get("fallback"))

    for accepted_image in accepted:
        destination = unique_path(project.project_dir / "dataset_captioned" / accepted_image.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(accepted_image, destination)
    caption_project_images(project, project.trigger_word or project.project_name, project.train_type if project.train_type != "lora" else "character", captioner)

    panel_detection_path = report_dir / "panel_detection_report.json"
    text_cleaning_path = report_dir / "text_cleaning_report.json"
    panel_quality_path = report_dir / "panel_quality_report.json"
    dedupe_path = report_dir / "dedupe_report.json"
    _write_json(panel_detection_path, {"items": [asdict(result) for result in detections]})
    _write_json(text_cleaning_path, {"items": [asdict(result) for _, _, result in cleaned]})
    _write_json(panel_quality_path, {"items": quality_rows})
    _write_json(dedupe_path, {"removed_duplicates": removed_duplicates})

    project.manga_pipeline_enabled = True
    project.panel_detector = panel_detector
    project.text_cleaner = text_cleaner
    project.captioner = captioner
    project.image_count_pages = len(pages)
    project.image_count_panels_raw = len(raw_panels)
    project.image_count_panels_cleaned = len(cleaned)
    project.image_count_panels_accepted = len(accepted)
    project.image_count_panels_needs_review = len(needs_review)
    project.image_count_captioned = len(list_supported_images(project.project_dir / "dataset_captioned"))
    project.fallback_panel_count = fallback_count
    project.current_stage = "manga_dataset_built"
    project.save()
    reports = {
        "manga_build_plan": str(plan_path),
        "panel_detection_report": str(panel_detection_path),
        "text_cleaning_report": str(text_cleaning_path),
        "panel_quality_report": str(panel_quality_path),
        "dedupe_report": str(dedupe_path),
        **{f"contact_sheet_{key}": value for key, value in contact_sheets.items()},
    }
    return MangaBuildResult(
        project.project_name,
        False,
        panel_detector,
        text_cleaner,
        captioner,
        quality,
        len(pages),
        len(raw_panels),
        len(cleaned),
        len(accepted),
        len(needs_review),
        fallback_count,
        reports,
        warnings,
        errors,
    )
