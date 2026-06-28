from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib


@dataclass(frozen=True)
class AppConfig:
    """Small wrapper around config data loaded from YAML or TOML."""

    path: Path
    data: dict[str, Any]


def load_config(path: Path) -> AppConfig:
    """Load a YAML or TOML config file."""
    config_path = path.expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    suffix = config_path.suffix.lower()
    with config_path.open("rb") as file:
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(file) or {}
        elif suffix == ".toml":
            data = tomllib.load(file)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return AppConfig(path=config_path, data=data)


def load_preset(name: str) -> AppConfig:
    """Load a bundled preset by name, without the .yaml suffix."""
    preset_path = Path(__file__).parent / "presets" / f"{name}.yaml"
    return load_config(preset_path)
