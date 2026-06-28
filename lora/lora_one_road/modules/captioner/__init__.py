from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from lora_one_road.modules.captioner.base import BaseCaptioner, CaptionContext, CaptionMode
from lora_one_road.modules.captioner.filename_captioner import FilenameCaptioner
from lora_one_road.modules.captioner.sidecar_captioner import SidecarCaptioner, split_tags
from lora_one_road.modules.captioner.template_captioner import TemplateCaptioner
from lora_one_road.modules.captioner.wd14_adapter import WD14Adapter
from lora_one_road.project import ProjectState
from lora_one_road.utils.image_utils import is_supported_image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaptionImageResult:
    image_filename: str
    caption_filename: str | None
    final_caption: str
    caption_mode: str
    warnings: list[str]


@dataclass(frozen=True)
class CaptionResult:
    captioned_at: str
    caption_mode: str
    trigger_word: str
    train_type: str
    total_images: int
    caption_count: int
    images: list[CaptionImageResult]
    report_path: Path

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["report_path"] = str(self.report_path)
        return data


def load_replace_tags(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"replace_tags file does not exist: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("replace_tags YAML root must be a mapping")
    return {str(key).strip(): str(value).strip() for key, value in data.items() if str(key).strip()}


def normalize_caption_tags(
    tags: list[str],
    trigger_word: str,
    append_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    replace_tags: dict[str, str] | None = None,
) -> list[str]:
    replace_tags = replace_tags or {}
    remove_set = {tag.casefold() for tag in (remove_tags or []) if tag.strip()}
    normalized: list[str] = []
    seen: set[str] = set()

    def add_tag(raw_tag: str) -> None:
        tag = replace_tags.get(raw_tag, raw_tag).strip()
        if not tag:
            return
        if tag.casefold() in remove_set and tag != trigger_word:
            return
        key = tag.casefold()
        if key in seen:
            return
        seen.add(key)
        normalized.append(tag)

    add_tag(trigger_word)
    for tag in tags:
        if tag.casefold() != trigger_word.casefold():
            add_tag(tag)
    for tag in append_tags or []:
        if tag.casefold() != trigger_word.casefold():
            add_tag(tag)
    return normalized


def build_captioner(mode: CaptionMode, project: ProjectState | None = None) -> BaseCaptioner:
    captioners: dict[str, BaseCaptioner] = {
        "template": TemplateCaptioner(),
        "filename": FilenameCaptioner(),
        "sidecar": SidecarCaptioner(),
        "wd14": WD14Adapter(project.external_tools.get("wd14", {}) if project else {}, dry_run=False, fallback=TemplateCaptioner()),
    }
    if mode not in captioners:
        raise ValueError(f"Unsupported caption mode: {mode}")
    return captioners[mode]


def caption_project_images(
    project: ProjectState,
    trigger_word: str,
    train_type: str,
    caption_mode: CaptionMode = "template",
    append_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    replace_tags: dict[str, str] | None = None,
) -> CaptionResult:
    captioned_dir = project.project_dir / "dataset_captioned"
    captioned_dir.mkdir(parents=True, exist_ok=True)
    captioner = build_captioner(caption_mode, project)
    context = CaptionContext(project=project, trigger_word=trigger_word, train_type=train_type)
    results: list[CaptionImageResult] = []
    caption_count = 0
    image_paths = [path for path in sorted(captioned_dir.rglob("*")) if path.is_file() and is_supported_image(path)]
    batch_tags: dict[Path, tuple[list[str], list[str]]] = {}
    if hasattr(captioner, "generate_batch"):
        try:
            batch_tags = captioner.generate_batch(image_paths, context)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.exception("Could not run batch captioner: %s", exc)
    for image_path in image_paths:
        warnings: list[str] = []
        caption_path = image_path.with_suffix(".txt")
        final_caption = ""
        try:
            if image_path in batch_tags:
                raw_tags, caption_warnings = batch_tags[image_path]
            else:
                raw_tags, caption_warnings = captioner.generate_tags(image_path, context)
            warnings.extend(caption_warnings)
            tags = normalize_caption_tags(raw_tags, trigger_word, append_tags, remove_tags, replace_tags)
            final_caption = ", ".join(tags)
            caption_path.write_text(final_caption, encoding="utf-8")
            caption_count += 1
        except Exception as exc:
            logger.exception("Could not caption image %s: %s", image_path, exc)
            warnings.append("caption_failed")
        results.append(CaptionImageResult(image_path.name, caption_path.name if caption_path.exists() else None, final_caption, caption_mode, warnings))
    report_path = project.project_dir / "report" / "caption_report.json"
    result = CaptionResult(datetime.now(timezone.utc).isoformat(), caption_mode, trigger_word, train_type, len(image_paths), caption_count, results, report_path)
    report_path.write_text(json.dumps(result.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    project.trigger_word = trigger_word
    project.train_type = train_type
    project.image_count_captioned = caption_count
    project.captioner = caption_mode
    project.current_stage = "captioned"
    project.save()
    return result


def caption_images(
    project: ProjectState | None = None,
    trigger_word: str = "",
    train_type: str = "character",
    caption_mode: CaptionMode = "template",
    append_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    replace_tags: dict[str, str] | None = None,
) -> CaptionResult:
    if project is None:
        raise ValueError("project is required")
    return caption_project_images(project, trigger_word, train_type, caption_mode, append_tags, remove_tags, replace_tags)


__all__ = [
    "BaseCaptioner",
    "CaptionContext",
    "CaptionImageResult",
    "CaptionMode",
    "CaptionResult",
    "FilenameCaptioner",
    "SidecarCaptioner",
    "TemplateCaptioner",
    "WD14Adapter",
    "build_captioner",
    "caption_images",
    "caption_project_images",
    "load_replace_tags",
    "normalize_caption_tags",
    "split_tags",
]
