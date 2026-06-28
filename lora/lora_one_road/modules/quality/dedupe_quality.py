from __future__ import annotations

from pathlib import Path

from lora_one_road.utils.hash_utils import find_near_duplicates


def find_duplicate_images(paths: list[Path], threshold: int = 6) -> list[tuple[Path, Path, int]]:
    return find_near_duplicates(paths, threshold=threshold)
