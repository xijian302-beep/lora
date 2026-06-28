from __future__ import annotations

from pathlib import Path

from PIL import Image

from lora_one_road.modules.reporter import generate_project_report
from lora_one_road.modules.sampler import generate_sample_config, run_sampling
from lora_one_road.project import create_project, load_project


def test_generate_project_report_writes_html_and_recommended_usage(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("report_case", input_dir, output_dir, train_type="style", base_model_type="ill")
    state.trigger_word = "style_v1"
    state.save()
    Image.new("RGB", (64, 64), "white").save(state.project_dir / "dataset_captioned" / "sample.png")
    (state.project_dir / "dataset_captioned" / "sample.txt").write_text("style_v1, test", encoding="utf-8")
    (state.project_dir / "output_lora" / "style_epoch_003.safetensors").write_bytes(b"checkpoint")
    generate_sample_config(state, base_model_type="ill", backend="dry-run")
    run_sampling(state, backend="dry-run")

    result = generate_project_report(load_project(state.project_dir))

    assert result.html_report_path.exists()
    assert result.recommended_usage_path.exists()
    html = result.html_report_path.read_text(encoding="utf-8")
    usage = result.recommended_usage_path.read_text(encoding="utf-8")
    assert "report_case" in html
    assert "style_epoch_003.safetensors" in html
    assert "Sample Prompts" in html
    assert "<lora:style_epoch_003:0.8>" in usage
    assert "style_v1" in usage

    loaded = load_project(state.project_dir)
    assert loaded.current_stage == "report_generated"
