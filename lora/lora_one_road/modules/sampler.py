from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml

from lora_one_road.modules.sample_backends import ComfyUIBackend, DryRunSampleBackend, SamplingReport, WebUIBackend
from lora_one_road.project import ProjectState

logger = logging.getLogger(__name__)

SampleBackendName = Literal["dry-run", "webui", "comfyui"]
CHECKPOINT_SUFFIXES = {".safetensors", ".ckpt", ".pt"}

DEFAULT_ILLUSTRIOUS_PRESET: dict[str, Any] = {
    "base_model_type": "illustrious",
    "default_resolution": 1024,
    "default_lora_weight": 0.8,
    "recommended_lora_weight_min": 0.5,
    "recommended_lora_weight_max": 1.0,
    "positive_prefix": "masterpiece, best quality, high quality",
    "negative_prompt": "lowres, bad anatomy, bad hands, text, watermark, logo, signature, blurry, worst quality, low quality",
    "sample_steps": 28,
    "sample_cfg_scale": 5.0,
    "sampler_name": "Euler a",
    "scheduler": "normal",
    "width": 1024,
    "height": 1024,
    "seed": 12345,
}


@dataclass(frozen=True)
class CheckpointInfo:
    path: str
    name: str
    file_name: str
    size_bytes: int
    epoch: int | None
    modified_time: str
    recommended_weight: float
    mock: bool = False


@dataclass(frozen=True)
class SamplePrompt:
    name: str
    positive: str
    negative: str

    @property
    def prompt(self) -> str:
        return self.positive

    @property
    def negative_prompt(self) -> str:
        return self.negative


@dataclass(frozen=True)
class SampleConfigResult:
    project_name: str
    base_model_type: str
    trigger_word: str
    lora_files: list[CheckpointInfo]
    backend: str
    sample_settings: dict[str, Any]
    prompts: list[SamplePrompt]
    warnings: list[str]
    config_path: Path
    prompts_path: Path

    @property
    def checkpoints(self) -> list[CheckpointInfo]:
        return self.lora_files

    @property
    def recommended_prompts(self) -> list[SamplePrompt]:
        return self.prompts

    @property
    def jobs(self) -> list[dict[str, str]]:
        lora_name = self.lora_files[0].name if self.lora_files else "NO_LORA_CHECKPOINT_DRY_RUN"
        return [{"lora": lora_name, "prompt": prompt.name, "status": "planned"} for prompt in self.prompts]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "base_model_type": self.base_model_type,
            "trigger_word": self.trigger_word,
            "lora_files": [asdict(item) for item in self.lora_files],
            "backend": self.backend,
            "sample_settings": self.sample_settings,
            "prompts": [asdict(prompt) for prompt in self.prompts],
            "warnings": self.warnings,
        }


def normalize_base_model_type(value: str) -> str:
    normalized = (value or "").strip().lower().replace("-", "_")
    if normalized == "ill":
        return "illustrious"
    return normalized or "sdxl"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _load_preset(base_model_type: str) -> dict[str, Any]:
    normalized = normalize_base_model_type(base_model_type)
    preset_path = Path(__file__).resolve().parents[1] / "presets" / f"{normalized}_manga.yaml"
    if preset_path.exists():
        payload = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
        if isinstance(payload, dict):
            return {**DEFAULT_ILLUSTRIOUS_PRESET, **payload} if normalized == "illustrious" else payload
    if normalized == "illustrious":
        return dict(DEFAULT_ILLUSTRIOUS_PRESET)
    return {
        "base_model_type": normalized,
        "default_resolution": 1024 if normalized == "sdxl" else 512,
        "default_lora_weight": 0.8,
        "recommended_lora_weight_min": 0.6,
        "recommended_lora_weight_max": 0.9,
        "positive_prefix": "masterpiece, best quality, high quality",
        "negative_prompt": "lowres, bad anatomy, bad hands, text, watermark, logo, signature, blurry, worst quality, low quality",
        "sample_steps": 28,
        "sample_cfg_scale": 7.0,
        "sampler_name": "Euler a",
        "scheduler": "normal",
        "width": 1024 if normalized == "sdxl" else 512,
        "height": 1024 if normalized == "sdxl" else 512,
        "seed": 12345,
    }


def _extract_epoch(path: Path) -> int | None:
    patterns = [
        r"(?:epoch|e)[_-]?(\d+)",
        r"-(\d{1,6})$",
        r"(\d+)(?=\D*$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, path.stem, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def list_checkpoints(project: ProjectState, recommended_weight: float = 0.8) -> list[CheckpointInfo]:
    output_dir = project.project_dir / "output_lora"
    checkpoints: list[CheckpointInfo] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in CHECKPOINT_SUFFIXES:
            continue
        try:
            stat = path.stat()
            size_bytes = stat.st_size
            modified_time = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        except OSError as exc:
            logger.warning("Could not stat checkpoint %s: %s", path, exc)
            size_bytes = 0
            modified_time = ""
        try:
            relative = path.relative_to(project.project_dir).as_posix()
        except ValueError:
            relative = str(path)
        checkpoints.append(
            CheckpointInfo(
                path=relative,
                name=path.stem,
                file_name=path.name,
                size_bytes=size_bytes,
                epoch=_extract_epoch(path),
                modified_time=modified_time,
                recommended_weight=float(recommended_weight),
            )
        )
    return checkpoints


def _mock_checkpoint(project: ProjectState, recommended_weight: float) -> CheckpointInfo:
    return CheckpointInfo(
        path="",
        name=f"{project.project_name}_dry_run_no_checkpoint",
        file_name="",
        size_bytes=0,
        epoch=None,
        modified_time="",
        recommended_weight=float(recommended_weight),
        mock=True,
    )


def build_sample_prompts(project: ProjectState, preset: dict[str, Any]) -> list[SamplePrompt]:
    trigger_word = project.trigger_word or project.project_name
    prefix = str(preset.get("positive_prefix") or DEFAULT_ILLUSTRIOUS_PRESET["positive_prefix"])
    negative = str(preset.get("negative_prompt") or DEFAULT_ILLUSTRIOUS_PRESET["negative_prompt"])
    prompt_parts = [
        ("close-up portrait", "close-up portrait, looking at viewer"),
        ("upper body", "upper body, looking at viewer"),
        ("full body", "full body, standing, detailed outfit"),
        ("different outfit", "different outfit, alternate costume"),
        ("dynamic pose", "dynamic pose, expressive composition"),
        ("indoor scene", "indoor scene, detailed background"),
        ("outdoor scene", "outdoor scene, natural lighting"),
        ("monochrome manga panel", "monochrome manga panel, manga-style composition, detailed lineart"),
    ]
    prompts: list[SamplePrompt] = []
    for name, suffix in prompt_parts:
        prompts.append(SamplePrompt(name=name, positive=f"{trigger_word}, {prefix}, {suffix}", negative=negative))
    return prompts


def _sample_settings_from_preset(preset: dict[str, Any]) -> dict[str, Any]:
    return {
        "width": int(preset.get("width") or preset.get("default_resolution") or 1024),
        "height": int(preset.get("height") or preset.get("default_resolution") or 1024),
        "steps": int(preset.get("sample_steps") or 28),
        "cfg_scale": float(preset.get("sample_cfg_scale") or 5.0),
        "sampler_name": str(preset.get("sampler_name") or "Euler a"),
        "scheduler": str(preset.get("scheduler") or "normal"),
        "seed": int(preset.get("seed") or 12345),
    }


def write_sample_prompts(path: Path, prompts: list[SamplePrompt]) -> None:
    lines: list[str] = []
    for prompt in prompts:
        lines.extend([f"[{prompt.name}]", f"positive: {prompt.positive}", f"negative: {prompt.negative}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate_sample_config(
    project: ProjectState,
    base_model_type: str | None = None,
    backend: SampleBackendName = "dry-run",
    api_url: str | None = None,
    dry_run: bool = True,
) -> SampleConfigResult:
    """Generate report/sample_config.json and report/sample_prompts.txt."""
    normalized_base_model = normalize_base_model_type(base_model_type or project.base_model_type)
    backend_name = "dry-run" if dry_run and backend in {"webui", "comfyui"} else backend
    if backend_name not in {"dry-run", "webui", "comfyui"}:
        raise ValueError(f"Unsupported sample backend: {backend}")

    preset = _load_preset(normalized_base_model)
    weight = float(preset.get("default_lora_weight") or 0.8)
    checkpoints = list_checkpoints(project, recommended_weight=weight)
    warnings: list[str] = []
    if not checkpoints:
        checkpoints = [_mock_checkpoint(project, weight)]
        warnings.append("No real LoRA checkpoint found; dry-run sample config only.")
    if not api_url and backend_name in {"webui", "comfyui"}:
        warnings.append("base model/API path not configured; real sampling cannot run yet.")

    prompts = build_sample_prompts(project, preset)
    report_dir = project.project_dir / "report"
    config_path = report_dir / "sample_config.json"
    prompts_path = report_dir / "sample_prompts.txt"
    result = SampleConfigResult(
        project_name=project.project_name,
        base_model_type=normalized_base_model,
        trigger_word=project.trigger_word or project.project_name,
        lora_files=checkpoints,
        backend=backend_name,
        sample_settings=_sample_settings_from_preset(preset),
        prompts=prompts,
        warnings=warnings,
        config_path=config_path,
        prompts_path=prompts_path,
    )
    _write_json(config_path, result.to_json_dict())
    write_sample_prompts(prompts_path, prompts)

    project.base_model_type = normalized_base_model
    project.current_stage = "sample_config_generated"
    project.save()
    return result


def load_sample_config(project: ProjectState) -> dict[str, Any]:
    path = project.project_dir / "report" / "sample_config.json"
    if not path.exists():
        raise FileNotFoundError(f"sample_config.json not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("sample_config.json root must be an object")
    return payload


def _backend_for_name(name: SampleBackendName, api_url: str | None) -> DryRunSampleBackend | WebUIBackend | ComfyUIBackend:
    if name == "dry-run":
        return DryRunSampleBackend()
    if name == "webui":
        return WebUIBackend(api_url=api_url)
    if name == "comfyui":
        return ComfyUIBackend(api_url=api_url)
    raise ValueError(f"Unsupported sample backend: {name}")


def run_sampling(
    project: ProjectState,
    backend: SampleBackendName = "dry-run",
    api_url: str | None = None,
    base_model_type: str | None = None,
) -> SamplingReport:
    if not (project.project_dir / "report" / "sample_config.json").exists():
        generate_sample_config(project, base_model_type=base_model_type, backend=backend, api_url=api_url, dry_run=backend == "dry-run")
    sample_config = load_sample_config(project)
    sample_config["backend"] = backend
    output_dir = project.project_dir / "samples"
    sampler = _backend_for_name(backend, api_url)
    report = sampler.generate(sample_config, output_dir)
    report_path = project.project_dir / "report" / "sampling_report.json"
    payload = asdict(report)
    payload["report_path"] = str(report_path)
    _write_json(report_path, payload)
    project.current_stage = "sample_dry_run" if backend == "dry-run" else "sample_failed" if report.errors else "sampled"
    project.save()
    return SamplingReport(**{**payload, "report_path": str(report_path)})


def generate_samples(
    project: ProjectState | None = None,
    backend: SampleBackendName = "dry-run",
    api_url: str | None = None,
    dry_run: bool = True,
) -> SampleConfigResult | SamplingReport:
    if project is None:
        raise ValueError("project is required")
    if dry_run:
        return generate_sample_config(project, backend=backend, api_url=api_url, dry_run=True)
    return run_sampling(project, backend=backend, api_url=api_url)
