from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.captioner import caption_project_images
from lora_one_road.modules.cropper import prepare_dataset_images
from lora_one_road.project import create_project, load_project


def _project_with_captioned_image(tmp_path: Path, project_name: str = "caption_case") -> tuple[Path, object]:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project(project_name, input_dir, output_dir)
    Image.effect_noise((640, 640), 100).convert("RGB").save(state.project_dir / "dataset_clean" / "sample.png")
    prepare_dataset_images(state, mode="copy")
    return output_dir, state


def test_caption_creates_txt_for_every_image_and_trigger_first(tmp_path: Path) -> None:
    _, state = _project_with_captioned_image(tmp_path)

    result = caption_project_images(
        state,
        trigger_word="mychar_v1",
        train_type="character",
        caption_mode="template",
        append_tags=["high quality", "person"],
    )

    caption_path = state.project_dir / "dataset_captioned" / "sample.txt"
    assert result.caption_count == 1
    assert caption_path.exists()
    caption = caption_path.read_text(encoding="utf-8")
    assert caption.split(", ")[0] == "mychar_v1"
    assert caption.count("person") == 1


def test_sidecar_caption_is_read_and_normalized(tmp_path: Path) -> None:
    _, state = _project_with_captioned_image(tmp_path, "sidecar_case")
    sidecar = state.project_dir / "dataset_captioned" / "sample.txt"
    sidecar.write_text("blue eyes, mychar_v1, blue eyes, bad", encoding="utf-8")

    caption_project_images(
        state,
        trigger_word="mychar_v1",
        train_type="character",
        caption_mode="sidecar",
        remove_tags=["bad"],
    )

    caption = sidecar.read_text(encoding="utf-8")
    assert caption == "mychar_v1, blue eyes"


def test_caption_replace_tags(tmp_path: Path) -> None:
    _, state = _project_with_captioned_image(tmp_path, "replace_case")

    caption_project_images(
        state,
        trigger_word="style_v1",
        train_type="style",
        caption_mode="template",
        replace_tags={"detailed image": "illustration"},
    )

    caption = (state.project_dir / "dataset_captioned" / "sample.txt").read_text(encoding="utf-8")
    assert caption == "style_v1, illustration"


def test_caption_supports_chinese_paths(tmp_path: Path) -> None:
    input_dir = tmp_path / "输入"
    output_dir = tmp_path / "输出"
    input_dir.mkdir()
    state = create_project("中文项目", input_dir, output_dir)
    Image.effect_noise((640, 640), 100).convert("RGB").save(state.project_dir / "dataset_clean" / "角色.png")
    prepare_dataset_images(state, mode="copy")

    result = caption_project_images(
        state,
        trigger_word="角色_v1",
        train_type="anime_character",
        caption_mode="template",
    )

    assert result.caption_count == 1
    assert (state.project_dir / "dataset_captioned" / "角色.txt").exists()
    loaded = load_project(state.project_dir)
    assert loaded.trigger_word == "角色_v1"
    assert loaded.current_stage == "captioned"
