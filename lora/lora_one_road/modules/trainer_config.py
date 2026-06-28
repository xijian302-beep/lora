from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lora_one_road.config import AppConfig, load_preset
from lora_one_road.project import ProjectState

logger = logging.getLogger(__name__)

SUPPORTED_TRAIN_CONFIG_FIELDS = [
    "network_dim",
    "network_alpha",
    "unet_lr",
    "text_encoder_lr",
    "resolution",
    "batch_size",
    "epochs",
    "save_every_n_epochs",
    "mixed_precision",
    "optimizer",
    "base_model_path",
    "output_name",
]


@dataclass(frozen=True)
class TrainingConfigResult:
    config_path: Path
    command_path: Path
    train_command: str
    config: dict[str, Any]


def build_training_config(preset: AppConfig, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge a preset with explicit override values."""
    config = dict(preset.data)
    overrides = overrides or {}
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    return config


def _toml_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    return _toml_quote(str(value))


def write_toml(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{key} = {_toml_value(values[key])}" for key in sorted(values)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def normalize_train_config(project: ProjectState, preset_name: str, raw_config: dict[str, Any]) -> dict[str, Any]:
    output_name = str(raw_config.get("output_name") or project.project_name)
    base_model_path = str(raw_config.get("base_model_path") or "")
    optimizer = str(raw_config.get("optimizer") or raw_config.get("optimizer_type") or "AdamW8bit")
    batch_size = int(raw_config.get("batch_size") or raw_config.get("train_batch_size") or 1)
    epochs = int(raw_config.get("epochs") or raw_config.get("max_train_epochs") or 10)

    config = {
        "preset": preset_name,
        "project_name": project.project_name,
        "train_type": raw_config.get("train_type", project.train_type),
        "base_model_type": raw_config.get("base_model_type", project.base_model_type),
        "network_dim": int(raw_config.get("network_dim", 32)),
        "network_alpha": int(raw_config.get("network_alpha", 16)),
        "unet_lr": float(raw_config.get("unet_lr", raw_config.get("learning_rate", 0.0001))),
        "text_encoder_lr": float(raw_config.get("text_encoder_lr", 0.00005)),
        "resolution": int(raw_config.get("resolution", 1024)),
        "batch_size": batch_size,
        "epochs": epochs,
        "save_every_n_epochs": int(raw_config.get("save_every_n_epochs", 1)),
        "mixed_precision": str(raw_config.get("mixed_precision", "fp16")),
        "optimizer": optimizer,
        "base_model_path": base_model_path,
        "output_name": output_name,
        "caption_extension": ".txt",
        "train_data_dir": str((project.project_dir / "dataset_captioned").resolve()),
        "output_dir": str((project.project_dir / "output_lora").resolve()),
        "logging_dir": str((project.project_dir / "logs").resolve()),
    }

    # Common sd-scripts/kohya aliases. They are redundant by design and make the
    # generated config easier to hand off to external training scripts later.
    config["pretrained_model_name_or_path"] = base_model_path
    config["train_batch_size"] = batch_size
    config["max_train_epochs"] = epochs
    config["optimizer_type"] = optimizer
    return config


def build_train_command(config_path: Path, launcher: str = "accelerate", script: str = "train_network.py") -> str:
    command = [launcher, "launch", script, "--config_file", str(config_path)]
    return subprocess.list2cmdline(command)


def generate_training_config(
    project: ProjectState,
    preset_name: str,
    overrides: dict[str, Any] | None = None,
    launcher: str = "accelerate",
    script: str = "train_network.py",
) -> TrainingConfigResult:
    preset = load_preset(preset_name)
    raw_config = build_training_config(preset, overrides=overrides)
    config = normalize_train_config(project, preset_name, raw_config)

    train_config_dir = project.project_dir / "train_config"
    config_path = train_config_dir / "config.toml"
    command_path = train_config_dir / "train_command.txt"
    write_toml(config_path, config)
    train_command = build_train_command(config_path, launcher=launcher, script=script)
    command_path.write_text(train_command + "\n", encoding="utf-8")

    project.generated_config_path = str(config_path.resolve())
    project.last_train_command = train_command
    project.train_type = str(config["train_type"])
    project.base_model_type = str(config["base_model_type"])
    project.current_stage = "config_generated"
    project.save()

    logger.info("Generated training config preset=%s config_path=%s", preset_name, config_path)
    return TrainingConfigResult(
        config_path=config_path,
        command_path=command_path,
        train_command=train_command,
        config=config,
    )
