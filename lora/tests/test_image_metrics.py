from __future__ import annotations

from PIL import Image, ImageFilter

from lora_one_road.utils.image_metrics import blank_ratio, blur_score


def test_blank_ratio_detects_blank_image() -> None:
    assert blank_ratio(Image.new("RGB", (32, 32), "white")) == 1.0
    assert blank_ratio(Image.new("RGB", (32, 32), "black")) == 0.0


def test_blur_score_distinguishes_blurry_image() -> None:
    sharp = Image.effect_noise((128, 128), 100).convert("RGB")
    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=6))

    assert blur_score(sharp) > blur_score(blurry)
