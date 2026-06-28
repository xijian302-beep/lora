from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from lora_one_road.project import ProjectState
from lora_one_road.utils.file_utils import copy_file_unique
from lora_one_road.utils.image_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    get_image_metadata,
    is_supported_image,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScannedFile:
    path: str
    file_name: str
    size_bytes: int
    format: str
    width: int | None
    height: int | None
    aspect_ratio: float | None
    supported: bool
    copied_from: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ScanResult:
    scanned_at: str
    input_dir: str
    total_files: int
    image_count: int
    files: list[ScannedFile]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def copy_input_files_to_raw(source_dir: Path, raw_dir: Path) -> list[tuple[Path, Path]]:
    """Copy source files into project/input_raw and return source/destination pairs."""
    copied: list[tuple[Path, Path]] = []
    if source_dir.resolve() == raw_dir.resolve():
        return copied

    for source_path in sorted(source_dir.rglob("*")):
        if not source_path.is_file():
            continue
        try:
            relative_path = source_path.relative_to(source_dir)
            destination = raw_dir / relative_path
            copied_path = copy_file_unique(source_path, destination)
            copied.append((source_path.resolve(), copied_path.resolve()))
        except OSError as exc:
            logger.warning("Could not copy source file %s: %s", source_path, exc)
    return copied


def scan_images(input_dir: Path, copied_from: dict[Path, Path] | None = None) -> list[ScannedFile]:
    """Recursively scan files in an input directory."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    copied_from = copied_from or {}
    files: list[ScannedFile] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue

        supported = is_supported_image(path)
        try:
            size_bytes = path.stat().st_size
        except OSError as exc:
            logger.warning("Could not stat file %s: %s", path, exc)
            size_bytes = 0

        width: int | None = None
        height: int | None = None
        image_format: str | None = None
        aspect_ratio: float | None = None
        error: str | None = None
        if supported:
            width, height, image_format, aspect_ratio, error = get_image_metadata(path)

        resolved_path = path.resolve()
        original_path = copied_from.get(resolved_path)
        files.append(
            ScannedFile(
                path=str(resolved_path),
                file_name=path.name,
                size_bytes=size_bytes,
                format=image_format or path.suffix.lower().lstrip("."),
                width=width,
                height=height,
                aspect_ratio=aspect_ratio,
                supported=supported,
                copied_from=str(original_path) if original_path else None,
                error=error,
            )
        )
    return files


def count_all_files(input_dir: Path) -> int:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    return sum(1 for path in input_dir.rglob("*") if path.is_file())


def scan_project_images(project: ProjectState, input_dir: Path | None = None) -> ScanResult:
    source_dir = (input_dir or Path(project.input_dir)).expanduser().resolve()
    raw_dir = project.project_dir / "input_raw"
    copied_pairs = copy_input_files_to_raw(source_dir, raw_dir)
    copied_from = {destination: source for source, destination in copied_pairs}

    files = scan_images(raw_dir, copied_from=copied_from)
    total_files = count_all_files(raw_dir)
    image_count = sum(1 for file in files if file.supported)

    report_dir = project.project_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "scan_report.json"

    result = ScanResult(
        scanned_at=datetime.now(timezone.utc).isoformat(),
        input_dir=str(raw_dir),
        total_files=total_files,
        image_count=image_count,
        files=files,
        report_path=report_path,
    )

    report_path.write_text(
        json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    project.image_count_raw = image_count
    project.current_stage = "scanned"
    project.save()

    logger.info(
        "Scanned input_dir=%s total_files=%s image_count=%s supported=%s",
        raw_dir,
        total_files,
        image_count,
        ",".join(sorted(SUPPORTED_IMAGE_EXTENSIONS)),
    )
    return result
