from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

from lora_one_road.config import load_preset
from lora_one_road.modules.trainer_config import (
    SUPPORTED_TRAIN_CONFIG_FIELDS,
    build_training_config,
    generate_training_config,
)
from lora_one_road.project import create_project, load_project


def test_load_preset_and_build_training_config() -> None:
    preset = load_preset("sdxl_character")
    config = build_training_config(preset)

    assert config["name"] == "sdxl_character"
    assert config["base_model_type"] == "sdxl"
    for field_name in SUPPORTED_TRAIN_CONFIG_FIELDS:
        assert field_name in config


def test_generate_training_config_writes_toml_and_command(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "projects"
    input_dir.mkdir()
    state = create_project("config_case", input_dir, output_dir)

    result = generate_training_config(
        state,
        preset_name="sdxl_character",
        overrides={
            "network_dim": 64,
            "network_alpha": 32,
            "unet_lr": 0.0002,
            "text_encoder_lr": 0.00001,
            "resolution": 1024,
            "batch_size": 2,
            "epochs": 4,
            "save_every_n_epochs": 2,
            "mixed_precision": "bf16",
            "optimizer": "AdamW",
            "base_model_path": "D:/models/base model.safetensors",
            "output_name": "my_lora",
        },
    )

    assert result.config_path.exists()
    assert result.command_path.exists()
    assert "train_network.py" in result.train_command

    config = tomllib.loads(result.config_path.read_text(encoding="utf-8"))
    for field_name in SUPPORTED_TRAIN_CONFIG_FIELDS:
        assert field_name in config
    assert config["network_dim"] == 64
    assert config["network_alpha"] == 32
    assert config["unet_lr"] == 0.0002
    assert config["text_encoder_lr"] == 0.00001
    assert config["batch_size"] == 2
    assert config["epochs"] == 4
    assert config["save_every_n_epochs"] == 2
    assert config["mixed_precision"] == "bf16"
    assert config["optimizer"] == "AdamW"
    assert config["base_model_path"] == "D:/models/base model.safetensors"
    assert config["output_name"] == "my_lora"
    assert config["caption_extension"] == ".txt"
    assert config["train_data_dir"].endswith("dataset_captioned")
    assert config["output_dir"].endswith("output_lora")

    loaded = load_project(state.project_dir)
    assert loaded.generated_config_path == str(result.config_path.resolve())
    assert loaded.last_train_command == result.train_command
    assert loaded.current_stage == "config_generated"
