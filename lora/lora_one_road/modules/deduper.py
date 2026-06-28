from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from lora_one_road.project import ProjectState
from lora_one_road.utils.file_utils import copy_file_unique, is_relative_to
from lora_one_road.utils.image_utils import HashMethod, calculate_image_hash, is_supported_image
from lora_one_road.utils.panel_utils import list_supported_images

logger = logging.getLogger(__name__)
DeduperSource = Literal["clean", "panels", "captioned"]


@dataclass(frozen=True)
class DuplicateImageResult:
    path: str
    status: str
    hash: str | None
    matched_path: str | None
    distance: int | None
    rejected_path: str | None
    error: str | None = None


@dataclass(frozen=True)
class DuplicateResult:
    deduped_at: str
    hash_method: str
    hash_threshold: int
    source: str
    total_files: int
    kept_count: int
    duplicate_count: int
    images: list[DuplicateImageResult]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def _mark_panel_report_duplicates(project: ProjectState, duplicate_paths: list[Path]) -> None:
    if not duplicate_paths:
        return
    report_path = project.project_dir / "report" / "panel_split_report.json"
    if not report_path.exists():
        return

    duplicate_names = {path.name for path in duplicate_paths}
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not update panel split report after dedupe: %s", exc)
        return

    changed = 0
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        item_changed = 0
        for panel in item.get("panels", []):
            if not isinstance(panel, dict):
                continue
            if panel.get("status") == "accepted" and panel.get("output_image") in duplicate_names:
                panel["status"] = "duplicate"
                panel["reject_reason"] = "duplicate"
                item_changed += 1
                changed += 1
        if item_changed:
            item["accepted_count"] = max(0, int(item.get("accepted_count", 0)) - item_changed)
            item["rejected_count"] = int(item.get("rejected_count", 0)) + item_changed
            if int(item.get("accepted_count", 0)) == 0 and item.get("status") == "ok":
                item["status"] = "deduped"

    if not changed:
        return

    payload["total_panels_accepted"] = max(0, int(payload.get("total_panels_accepted", 0)) - changed)
    payload["total_panels_rejected"] = int(payload.get("total_panels_rejected", 0)) + changed
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def dedupe_project_images(
    project: ProjectState,
    hash_threshold: int = 6,
    hash_method: HashMethod = "phash",
    source: DeduperSource | None = None,
) -> DuplicateResult:
    source = source or ("panels" if list_supported_images(project.project_dir / "dataset_panels") else "clean")
    source_dirs = {
        "clean": project.project_dir / "dataset_clean",
        "panels": project.project_dir / "dataset_panels",
        "captioned": project.project_dir / "dataset_captioned",
    }
    if source not in source_dirs:
        raise ValueError(f"Unsupported dedupe source: {source}")
    source_dir = source_dirs[source]
    duplicate_dir = project.project_dir / "rejected" / "duplicate"
    duplicate_dir.mkdir(parents=True, exist_ok=True)

    kept: list[tuple[Path, object]] = []
    results: list[DuplicateImageResult] = []
    duplicate_paths: list[Path] = []
    duplicate_count = 0
    files = [path for path in sorted(source_dir.rglob("*")) if path.is_file() and is_supported_image(path)]

    for path in files:
        image_hash = calculate_image_hash(path, hash_method)
        if image_hash is None:
            results.append(
                DuplicateImageResult(
                    path=str(path.resolve()),
                    status="error",
                    hash=None,
                    matched_path=None,
                    distance=None,
                    rejected_path=None,
                    error="could_not_hash",
                )
            )
            continue

        matched_path: Path | None = None
        matched_distance: int | None = None
        for kept_path, kept_hash in kept:
            distance = image_hash - kept_hash
            if distance <= hash_threshold:
                matched_path = kept_path
                matched_distance = int(distance)
                break

        if matched_path is None:
            kept.append((path, image_hash))
            results.append(
                DuplicateImageResult(
                    path=str(path.resolve()),
                    status="kept",
                    hash=str(image_hash),
                    matched_path=None,
                    distance=None,
                    rejected_path=None,
                )
            )
            continue

        rejected_path: Path | None = None
        try:
            rejected_path = copy_file_unique(path, duplicate_dir / path.name)
            if is_relative_to(path, source_dir):
                path.unlink(missing_ok=True)
            duplicate_count += 1
            duplicate_paths.append(path)
        except OSError as exc:
            logger.exception("Could not move duplicate copy for %s: %s", path, exc)

        results.append(
            DuplicateImageResult(
                path=str(path.resolve()),
                status="duplicate",
                hash=str(image_hash),
                matched_path=str(matched_path.resolve()),
                distance=matched_distance,
                rejected_path=str(rejected_path.resolve()) if rejected_path else None,
            )
        )

    report_path = project.project_dir / "report" / "duplicate_report.json"
    result = DuplicateResult(
        deduped_at=datetime.now(timezone.utc).isoformat(),
        hash_method=hash_method,
        hash_threshold=hash_threshold,
        source=source,
        total_files=len(files),
        kept_count=len(kept),
        duplicate_count=duplicate_count,
        images=results,
        report_path=report_path,
    )
    report_path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    if source == "panels":
        project.image_count_panels = len(kept)
        _mark_panel_report_duplicates(project, duplicate_paths)
    elif source == "captioned":
        project.image_count_captioned = len(kept)
    else:
        project.image_count_clean = len(kept)
    project.rejected_counts["duplicate"] = project.rejected_counts.get("duplicate", 0) + duplicate_count
    project.current_stage = "deduped"
    project.save()

    logger.info("Deduped %s dataset kept=%s duplicate=%s", source, len(kept), duplicate_count)
    return result


def dedupe_images(
    project: ProjectState | None = None,
    hash_threshold: int = 6,
    hash_method: HashMethod = "phash",
    source: DeduperSource | None = None,
) -> DuplicateResult:
    if project is None:
        raise ValueError("project is required")
    return dedupe_project_images(project, hash_threshold=hash_threshold, hash_method=hash_method, source=source)
