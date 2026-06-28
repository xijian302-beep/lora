from __future__ import annotations

from lora_one_road.modules.scanner import ScanResult, scan_project_images
from lora_one_road.project import ProjectState


def run_scan_stage(project: ProjectState) -> ScanResult:
    """Run the first implemented pipeline stage."""
    return scan_project_images(project)

