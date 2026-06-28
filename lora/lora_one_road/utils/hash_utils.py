from __future__ import annotations

from pathlib import Path

import imagehash

from lora_one_road.utils.image_io import open_image_safe


def phash(path: Path) -> imagehash.ImageHash | None:
    image = open_image_safe(path)
    return imagehash.phash(image) if image is not None else None


def dhash(path: Path) -> imagehash.ImageHash | None:
    image = open_image_safe(path)
    return imagehash.dhash(image) if image is not None else None


def average_hash(path: Path) -> imagehash.ImageHash | None:
    image = open_image_safe(path)
    return imagehash.average_hash(image) if image is not None else None


def hamming_distance(left: imagehash.ImageHash, right: imagehash.ImageHash) -> int:
    return int(left - right)


def find_near_duplicates(paths: list[Path], threshold: int = 6) -> list[tuple[Path, Path, int]]:
    seen: list[tuple[Path, imagehash.ImageHash]] = []
    duplicates: list[tuple[Path, Path, int]] = []
    for path in paths:
        value = phash(path)
        if value is None:
            continue
        for seen_path, seen_hash in seen:
            distance = hamming_distance(value, seen_hash)
            if distance <= threshold:
                duplicates.append((path, seen_path, distance))
                break
        else:
            seen.append((path, value))
    return duplicates
