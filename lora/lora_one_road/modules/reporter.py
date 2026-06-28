from __future__ import annotations

import html
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lora_one_road.modules.sampler import (
    CheckpointInfo,
    SamplePrompt,
    build_sample_prompts,
    list_checkpoints,
    normalize_base_model_type,
    _load_preset,
)
from lora_one_road.project import ProjectState
from lora_one_road.utils.panel_utils import list_supported_images


@dataclass(frozen=True)
class ReportResult:
    html_report_path: Path
    recommended_usage_path: Path
    checkpoints: list[CheckpointInfo]
    recommended_prompts: list[SamplePrompt]

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["html_report_path"] = str(self.html_report_path)
        data["recommended_usage_path"] = str(self.recommended_usage_path)
        return data


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _count_images(path: Path) -> int:
    return len(list_supported_images(path))


def _relative_link(target: Path, report_dir: Path) -> str:
    try:
        return target.relative_to(report_dir).as_posix()
    except ValueError:
        return target.as_posix()


def _li(items: list[str]) -> str:
    if not items:
        return "<li>None</li>"
    return "".join(f"<li>{html.escape(item)}</li>" for item in items)


def _table(rows: list[tuple[str, str | int | float]]) -> str:
    cells = "".join(f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>" for key, value in rows)
    return f"<table>{cells}</table>"


def _quality_summary(project: ProjectState) -> tuple[dict[str, int], list[str]]:
    report = _read_json_if_exists(project.project_dir / "report" / "panel_quality_report.json") or {}
    items = [item for item in report.get("items", []) if isinstance(item, dict)]
    decision_counts = Counter(str(item.get("decision") or "unknown") for item in items)
    reject_reasons = Counter(str(item.get("reject_reason") or "") for item in items if item.get("reject_reason"))
    return dict(decision_counts), [f"{reason}: {count}" for reason, count in reject_reasons.most_common(8)]


def build_recommended_usage_text(
    project: ProjectState,
    checkpoints: list[CheckpointInfo],
    prompts: list[SamplePrompt],
) -> str:
    base_model_type = normalize_base_model_type(project.base_model_type)
    preset = _load_preset(base_model_type)
    latest_name = "YOUR_LORA_NAME"
    if checkpoints and not checkpoints[0].mock:
        latest = sorted(checkpoints, key=lambda item: (item.epoch is None, item.epoch or -1, item.file_name))[-1]
        latest_name = latest.name
    weight_min = preset.get("recommended_lora_weight_min", 0.6)
    weight_max = preset.get("recommended_lora_weight_max", 0.9)
    weight = preset.get("default_lora_weight", 0.8)
    trigger_word = project.trigger_word or project.project_name
    negative = prompts[0].negative if prompts else str(preset.get("negative_prompt") or "")
    example_prompt = f"{trigger_word}, {preset.get('positive_prefix', 'masterpiece, best quality, high quality')}, manga style, detailed lineart"
    return "\n".join(
        [
            f"Base model type: {base_model_type.title()}",
            f"Trigger word: {trigger_word}",
            f"Recommended LoRA weight: {weight_min}-{weight_max}",
            "",
            "Example prompt:",
            example_prompt,
            "",
            "Negative prompt:",
            negative,
            "",
            "Usage:",
            f"<lora:{latest_name}:{weight}>, {trigger_word}, {preset.get('positive_prefix', 'masterpiece, best quality, high quality')}",
            "",
            "Notes:",
            "- Use lower LoRA weight if the image becomes over-stylized.",
            "- Use higher LoRA weight if the character/style is too weak.",
            "- Check sample grids from multiple epochs before selecting the final LoRA.",
        ]
    ) + "\n"


def build_html_report(
    project: ProjectState,
    checkpoints: list[CheckpointInfo],
    prompts: list[SamplePrompt],
) -> str:
    report_dir = project.project_dir / "report"
    sample_config = _read_json_if_exists(report_dir / "sample_config.json") or {}
    sampling_report = _read_json_if_exists(report_dir / "sampling_report.json") or {}
    quality_counts, reject_reasons = _quality_summary(project)
    contact_sheet_dir = report_dir / "contact_sheets"
    contact_sheet_links = []
    for name in ["accepted_sheet_001.jpg", "needs_review_sheet_001.jpg", "rejected_sheet_001.jpg"]:
        path = contact_sheet_dir / name
        if path.exists():
            contact_sheet_links.append(f'<a href="{html.escape(_relative_link(path, report_dir))}">{html.escape(name)}</a>')
    real_panel_splitting = bool(project.panel_detector == "magi" and project.image_count_panels_raw > project.image_count_pages)
    average_panels_per_page = (project.image_count_panels_raw / project.image_count_pages) if project.image_count_pages else 0.0
    sample_prompts = sample_config.get("prompts") if isinstance(sample_config.get("prompts"), list) else []
    sampling_items = sampling_report.get("items") if isinstance(sampling_report.get("items"), list) else []
    checkpoint_rows = "".join(
        "<tr>"
        f"<td>{html.escape(checkpoint.file_name or checkpoint.name)}</td>"
        f"<td>{checkpoint.size_bytes}</td>"
        f"<td>{checkpoint.epoch if checkpoint.epoch is not None else 'unknown'}</td>"
        f"<td>{html.escape(checkpoint.modified_time)}</td>"
        "</tr>"
        for checkpoint in checkpoints
    )
    if not checkpoint_rows:
        checkpoint_rows = "<tr><td colspan=\"4\">No real LoRA checkpoint found.</td></tr>"
    prompt_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(prompt.get('name') or 'sample'))}</td>"
        f"<td>{html.escape(str(prompt.get('positive') or ''))}</td>"
        f"<td>{html.escape(str(prompt.get('negative') or ''))}</td>"
        f"<td>{html.escape(str((sample_config.get('lora_files') or [{}])[0].get('recommended_weight', '')))}</td>"
        "</tr>"
        for prompt in sample_prompts
        if isinstance(prompt, dict)
    )
    sample_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('prompt_name') or ''))}</td>"
        f"<td>{html.escape(str(item.get('lora') or ''))}</td>"
        f"<td>{html.escape(str(item.get('status') or ''))}</td>"
        "</tr>"
        for item in sampling_items
        if isinstance(item, dict)
    )
    if not sample_rows:
        sample_rows = "<tr><td colspan=\"3\">No sampling report items yet.</td></tr>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>LoraOneRoad Report - {html.escape(project.project_name)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; line-height: 1.45; color: #202124; }}
    h1, h2 {{ margin: 20px 0 8px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 8px 0 18px; }}
    th, td {{ border: 1px solid #d0d7de; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f6f8fa; }}
    code {{ background: #f6f8fa; padding: 2px 4px; }}
    .warn {{ color: #8a5a00; }}
  </style>
</head>
<body>
  <h1>{html.escape(project.project_name)}</h1>
  <p>Generated at {html.escape(datetime.now(timezone.utc).isoformat())}</p>

  <h2>Project</h2>
  {_table([
      ("project_name", project.project_name),
      ("base_model_type", normalize_base_model_type(project.base_model_type)),
      ("trigger_word", project.trigger_word or project.project_name),
      ("current_stage", project.current_stage),
  ])}

  <h2>Dataset Statistics</h2>
  {_table([
      ("dataset_clean", _count_images(project.project_dir / "dataset_clean")),
      ("dataset_panels_raw", _count_images(project.project_dir / "dataset_panels_raw")),
      ("dataset_panels_accepted", _count_images(project.project_dir / "dataset_panels_accepted")),
      ("dataset_captioned", _count_images(project.project_dir / "dataset_captioned")),
      ("needs_review", _count_images(project.project_dir / "dataset_panels_needs_review")),
      ("rejected_counts", json.dumps(project.rejected_counts, ensure_ascii=False)),
  ])}

  <h2>Manga Pipeline</h2>
  {_table([
      ("panel_detector", project.panel_detector or "n/a"),
      ("text_cleaner", project.text_cleaner or "n/a"),
      ("captioner", project.captioner or "n/a"),
      ("real_panel_splitting", str(real_panel_splitting).lower()),
      ("average_panels_per_page", f"{average_panels_per_page:.2f}"),
  ])}

  <h2>Quality Summary</h2>
  {_table([(key, value) for key, value in quality_counts.items()] or [("items", 0)])}
  <ul>{_li(reject_reasons)}</ul>

  <h2>Contact Sheets</h2>
  <ul>{''.join(f'<li>{link}</li>' for link in contact_sheet_links) or '<li>None</li>'}</ul>

  <h2>LoRA Checkpoints</h2>
  <table><tr><th>filename</th><th>size</th><th>epoch</th><th>modified</th></tr>{checkpoint_rows}</table>

  <h2>Sample Prompts</h2>
  <table><tr><th>name</th><th>positive</th><th>negative</th><th>LoRA weight</th></tr>{prompt_rows}</table>

  <h2>Sampling Result</h2>
  <p>Backend: {html.escape(str(sampling_report.get("backend") or "not run"))}</p>
  <p>Real images generated: {html.escape(str(sampling_report.get("real_images_generated", False)).lower())}</p>
  <table><tr><th>prompt</th><th>LoRA</th><th>status</th></tr>{sample_rows}</table>

  <h2>Recommended Usage</h2>
  <pre>{html.escape(build_recommended_usage_text(project, checkpoints, prompts))}</pre>
</body>
</html>
"""


def generate_project_report(project: ProjectState) -> ReportResult:
    base_model_type = normalize_base_model_type(project.base_model_type)
    preset = _load_preset(base_model_type)
    checkpoints = list_checkpoints(project, recommended_weight=float(preset.get("default_lora_weight", 0.8)))
    prompts = build_sample_prompts(project, preset)
    report_dir = project.project_dir / "report"
    html_report_path = report_dir / "index.html"
    recommended_usage_path = report_dir / "recommended_usage.txt"

    report_dir.mkdir(parents=True, exist_ok=True)
    recommended_usage_path.write_text(build_recommended_usage_text(project, checkpoints, prompts), encoding="utf-8")
    html_report_path.write_text(build_html_report(project, checkpoints, prompts), encoding="utf-8")

    project.base_model_type = base_model_type
    project.current_stage = "report_generated"
    project.save()
    return ReportResult(
        html_report_path=html_report_path,
        recommended_usage_path=recommended_usage_path,
        checkpoints=checkpoints,
        recommended_prompts=prompts,
    )
