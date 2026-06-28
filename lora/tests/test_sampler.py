from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_one_road.modules.sampler import generate_sample_config, list_checkpoints, normalize_base_model_type, run_sampling
from lora_one_road.project import create_project, load_project


def _project(tmp_path: Path, with_checkpoint: bool = True):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("sample_case", input_dir, output_dir, train_type="character", base_model_type="sdxl")
    state.trigger_word = "mychar_v1"
    state.save()
    Image.new("RGB", (64, 64), "white").save(state.project_dir / "dataset_captioned" / "sample.png")
    (state.project_dir / "dataset_captioned" / "sample.txt").write_text("mychar_v1, test", encoding="utf-8")
    if with_checkpoint:
        (state.project_dir / "output_lora" / "mychar_epoch_001.safetensors").write_bytes(b"checkpoint 1")
        (state.project_dir / "output_lora" / "mychar-000002.safetensors").write_bytes(b"checkpoint 2")
    return state


def test_normalize_ill_alias() -> None:
    assert normalize_base_model_type("ill") == "illustrious"


def test_list_checkpoints_extracts_epoch(tmp_path: Path) -> None:
    state = _project(tmp_path)

    checkpoints = list_checkpoints(state)

    assert [checkpoint.epoch for checkpoint in checkpoints] == [2, 1] or sorted(checkpoint.epoch for checkpoint in checkpoints if checkpoint.epoch) == [1, 2]
    assert {checkpoint.file_name for checkpoint in checkpoints} == {"mychar_epoch_001.safetensors", "mychar-000002.safetensors"}


def test_generate_sample_config_without_checkpoint_uses_mock_only(tmp_path: Path) -> None:
    state = _project(tmp_path, with_checkpoint=False)

    result = generate_sample_config(state, base_model_type="ill", backend="dry-run")

    assert result.config_path == state.project_dir / "report" / "sample_config.json"
    assert result.prompts_path.exists()
    assert result.base_model_type == "illustrious"
    assert len(result.prompts) >= 8
    assert all("mychar_v1" in prompt.positive for prompt in result.prompts)
    assert all(prompt.negative for prompt in result.prompts)
    assert result.lora_files[0].mock is True
    assert not list((state.project_dir / "output_lora").glob("*.safetensors"))

    payload = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert payload["base_model_type"] == "illustrious"
    assert payload["prompts"][0]["positive"].startswith("mychar_v1")


def test_dry_run_sampling_writes_report_without_images(tmp_path: Path) -> None:
    state = _project(tmp_path, with_checkpoint=False)
    generate_sample_config(state, base_model_type="illustrious", backend="dry-run")

    report = run_sampling(state, backend="dry-run")

    assert report.status == "ok"
    assert report.real_images_generated is False
    assert report.sample_count_planned >= 8
    assert report.sample_count_generated == 0
    assert (state.project_dir / "report" / "sampling_report.json").exists()
    assert not list((state.project_dir / "samples").rglob("*.png"))


def test_webui_without_api_url_fails(tmp_path: Path) -> None:
    state = _project(tmp_path)
    generate_sample_config(state, base_model_type="illustrious", backend="webui", dry_run=False)

    report = run_sampling(state, backend="webui", api_url=None)

    assert report.status == "failed"
    assert "api_url is not configured" in report.errors[0]


def test_generate_sample_config_updates_project_stage(tmp_path: Path) -> None:
    state = _project(tmp_path)

    generate_sample_config(state, base_model_type="illustrious", backend="dry-run")

    loaded = load_project(state.project_dir)
    assert loaded.current_stage == "sample_config_generated"
    assert loaded.base_model_type == "illustrious"
