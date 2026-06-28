from __future__ import annotations

import filecmp
from pathlib import Path
import shutil


def normalize_path(path: str | Path) -> Path:
    """Return an absolute Path while preserving Unicode and spaces."""
    return Path(path).expanduser().resolve()


def unique_path(path: Path) -> Path:
    """Return a non-existing sibling path by adding a numeric suffix when needed."""
    if not path.exists():
        return path

    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def copy_file_unique(source: Path, destination: Path) -> Path:
    """Copy a file to destination, avoiding accidental overwrites."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and filecmp.cmp(source, destination, shallow=False):
        return destination
    final_path = unique_path(destination)
    shutil.copy2(source, final_path)
    return final_path


def is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True
