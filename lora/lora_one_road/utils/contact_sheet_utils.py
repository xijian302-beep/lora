from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from lora_one_road.utils.image_io import open_image_safe


def generate_contact_sheet(
    items: list[tuple[Path, dict[str, object]]],
    output_path: Path,
    columns: int = 4,
    thumb_size: tuple[int, int] = (220, 220),
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        Image.new("RGB", (thumb_size[0], thumb_size[1]), "white").save(output_path)
        return output_path

    label_height = 80
    rows = (len(items) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size[0], rows * (thumb_size[1] + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (path, metadata) in enumerate(items):
        image = open_image_safe(path)
        if image is None:
            continue
        image.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        x = (index % columns) * thumb_size[0]
        y = (index // columns) * (thumb_size[1] + label_height)
        sheet.paste(image.convert("RGB"), (x, y))
        label = "\n".join(
            [
                path.name[:32],
                f"detector={metadata.get('detector_backend', '')}",
                f"cleaner={metadata.get('cleaner_backend', '')}",
                f"score={metadata.get('quality_score', '')}",
                f"{metadata.get('decision', '')}:{metadata.get('reject_reason', '')}",
            ]
        )
        draw.multiline_text((x + 4, y + thumb_size[1] + 4), label, fill="black", font=font)
    sheet.save(output_path)
    return output_path
