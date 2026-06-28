from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.utils.hash_utils import find_near_duplicates, hamming_distance, phash


def test_imagehash_detects_duplicate_images(tmp_path: Path) -> None:
    image = Image.effect_noise((128, 128), 100).convert("RGB")
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    image.save(first)
    image.save(second)

    assert hamming_distance(phash(first), phash(second)) == 0  # type: ignore[arg-type]
    assert find_near_duplicates([first, second], threshold=0) == [(second, first, 0)]
