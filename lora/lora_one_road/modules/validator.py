from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

from lora_one_road.utils.image_utils import SUPPORTED_IMAGE_EXTENSIONS
from lora_one_road.utils.hash_utils import find_near_duplicates
from lora_one_road.utils.image_io import open_image_safe
from lora_one_road.utils.panel_utils import list_supported_images
from lora_one_road.modules.sampler import CHECKPOINT_SUFFIXES, normalize_base_model_type

ValidationLevel = Literal["PASS", "WARN", "FAIL"]

REQUIRED_PROJECT_DIRS = [
    "input_raw",
    "dataset_clean",
    "dataset_panels",
    "dataset_captioned",
    "rejected",
    "train_config",
    "logs",
    "samples",
    "output_lora",
    "report",
]

REPORT_FILES = [
    "scan_report.json",
    "clean_report.json",
    "duplicate_report.json",
    "crop_report.json",
    "caption_report.json",
]


@dataclass(frozen=True)
class ValidationItem:
    level: ValidationLevel
    message: str

    def format(self) -> str:
        return f"[{self.level}] {self.message}"


@dataclass(frozen=True)
class ValidationResult:
    project_dir: Path
    items: list[ValidationItem]

    @property
    def fail_count(self) -> int:
        return sum(1 for item in self.items if item.level == "FAIL")

    @property
    def warn_count(self) -> int:
        return sum(1 for item in self.items if item.level == "WARN")

    @property
    def exit_code(self) -> int:
        return 1 if self.fail_count else 0

    def format_lines(self) -> list[str]:
        return [item.format() for item in self.items]


class ValidationCollector:
    def __init__(self) -> None:
        self.items: list[ValidationItem] = []

    def pass_(self, message: str) -> None:
        self.items.append(ValidationItem("PASS", message))

    def warn(self, message: str) -> None:
        self.items.append(ValidationItem("WARN", message))

    def fail(self, message: str) -> None:
        self.items.append(ValidationItem("FAIL", message))


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, str(exc)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"
    if not isinstance(value, dict):
        return None, "JSON root must be an object"
    return value, None


def _split_caption_tags(caption: str) -> list[str]:
    return [tag.strip() for tag in caption.replace("\n", ",").split(",")]


def _has_duplicate_tags(tags: list[str]) -> bool:
    normalized = [tag.casefold() for tag in tags if tag]
    return len(normalized) != len(set(normalized))


def _path_points_to(child: str, expected: Path) -> bool:
    try:
        return Path(child).expanduser().resolve() == expected.resolve()
    except OSError:
        return False


def _path_needs_quotes(path: Path) -> bool:
    return any(char.isspace() for char in str(path))


def _path_is_quoted_in_command(path: Path, command: str) -> bool:
    text = str(path)
    resolved = str(path.resolve())
    return f'"{text}"' in command or f'"{resolved}"' in command


def _validate_structure(project_dir: Path, collector: ValidationCollector) -> None:
    project_file = project_dir / "project.json"
    if project_file.exists():
        collector.pass_("project.json exists")
    else:
        collector.fail("project.json exists")

    for directory_name in REQUIRED_PROJECT_DIRS:
        path = project_dir / directory_name
        if path.is_dir():
            collector.pass_(f"{directory_name}/ exists")
        else:
            collector.fail(f"{directory_name}/ exists")


def _validate_project_json(project_dir: Path, collector: ValidationCollector) -> dict[str, Any] | None:
    project_file = project_dir / "project.json"
    if not project_file.exists():
        return None

    data, error = _read_json(project_file)
    if error:
        collector.fail(f"project.json is valid JSON ({error})")
        return None
    collector.pass_("project.json is valid JSON")
    assert data is not None

    for key in ["project_name", "input_dir", "output_dir", "current_stage"]:
        if data.get(key):
            collector.pass_(f"project.json {key} exists")
        else:
            collector.fail(f"project.json {key} exists")

    for key in ["image_count_raw", "image_count_clean"]:
        if isinstance(data.get(key), int):
            collector.pass_(f"project.json {key} is integer")
        else:
            collector.fail(f"project.json {key} is integer")

    if isinstance(data.get("image_count_panels", 0), int):
        collector.pass_("project.json image_count_panels is integer")
    else:
        collector.fail("project.json image_count_panels is integer")

    if isinstance(data.get("rejected_counts"), dict):
        collector.pass_("project.json rejected_counts is dict")
    else:
        collector.fail("project.json rejected_counts is dict")

    if data.get("panel_split_enabled"):
        if data.get("panel_split_mode"):
            collector.pass_("panel_split_mode is set when panel split is enabled")
        else:
            collector.fail("panel_split_mode is set when panel split is enabled")
        if isinstance(data.get("panel_rejected_counts"), dict):
            collector.pass_("panel_rejected_counts is dict")
        else:
            collector.fail("panel_rejected_counts is dict")

    current_stage = str(data.get("current_stage") or "")
    captioned_stages = {"captioned", "config_generated", "train_dry_run", "trained", "sample_config_generated", "sample_dry_run", "sampled", "sample_failed", "report_generated"}
    if current_stage in captioned_stages:
        if data.get("trigger_word"):
            collector.pass_("trigger_word is set after caption stage")
        else:
            collector.fail("trigger_word is set after caption stage")
        if data.get("train_type"):
            collector.pass_("train_type is set after caption stage")
        else:
            collector.fail("train_type is set after caption stage")

    config_stages = {"config_generated", "train_dry_run", "trained", "sample_config_generated", "sample_dry_run", "sampled", "sample_failed", "report_generated"}
    if current_stage in config_stages:
        generated_config_path = str(data.get("generated_config_path") or "")
        if generated_config_path and Path(generated_config_path).exists():
            collector.pass_("generated_config_path exists")
        else:
            collector.fail("generated_config_path exists after make-config stage")

    train_stages = {"train_dry_run", "trained", "sample_config_generated", "sample_dry_run", "sampled", "sample_failed", "report_generated"}
    if current_stage in train_stages:
        if str(data.get("last_train_command") or "").strip():
            collector.pass_("last_train_command is set after train dry-run")
        else:
            collector.fail("last_train_command is set after train dry-run")

    return data


def _validate_reports(project_dir: Path, collector: ValidationCollector) -> None:
    report_dir = project_dir / "report"
    for report_name in REPORT_FILES:
        report_path = report_dir / report_name
        if not report_path.exists():
            collector.warn(f"{report_name} not found, corresponding stage may not have been run")
            continue
        _, error = _read_json(report_path)
        if error:
            collector.fail(f"{report_name} is valid JSON ({error})")
        else:
            collector.pass_(f"{report_name} exists and is valid JSON")


def _validate_panel_split(project_dir: Path, project_data: dict[str, Any] | None, collector: ValidationCollector) -> None:
    if not project_data or not project_data.get("panel_split_enabled"):
        return

    panel_dir = project_dir / "dataset_panels"
    if panel_dir.is_dir():
        collector.pass_("dataset_panels/ exists when panel split is enabled")
    else:
        collector.fail("dataset_panels/ exists when panel split is enabled")

    panel_images = [
        path
        for path in sorted(panel_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    image_count_panels = project_data.get("image_count_panels")
    if isinstance(image_count_panels, int) and image_count_panels > 0:
        collector.pass_("image_count_panels is greater than 0")
    else:
        collector.fail("image_count_panels is greater than 0")

    report_path_text = str(project_data.get("panel_split_report_path") or "")
    report_path = Path(report_path_text) if report_path_text else project_dir / "report" / "panel_split_report.json"
    if not report_path.is_absolute():
        report_path = project_dir / report_path
    if report_path.exists():
        collector.pass_("panel_split_report.json exists")
    else:
        collector.fail("panel_split_report.json exists")
        return

    report, error = _read_json(report_path)
    if error:
        collector.fail(f"panel_split_report.json is valid JSON ({error})")
        return
    collector.pass_("panel_split_report.json is valid JSON")
    assert report is not None

    fallback_used_count = int(report.get("fallback_used_count") or 0)
    if fallback_used_count:
        collector.warn(f"panel detection fallback-to-tile used for {fallback_used_count} images")
    else:
        collector.pass_("panel detection did not require fallback-to-tile")

    missing_outputs: list[str] = []
    for item in report.get("items", []):
        if not isinstance(item, dict):
            continue
        for panel in item.get("panels", []):
            if not isinstance(panel, dict) or panel.get("status") != "accepted":
                continue
            output_image = str(panel.get("output_image") or "")
            if output_image and not (panel_dir / output_image).exists():
                missing_outputs.append(output_image)

    if missing_outputs:
        collector.fail(f"{len(missing_outputs)} accepted panels are missing output files")
    else:
        collector.pass_("all accepted panels exist in dataset_panels")

    captioned_images = [
        path
        for path in sorted((project_dir / "dataset_captioned").rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    if panel_images and captioned_images:
        if len(captioned_images) == len(panel_images):
            collector.pass_("dataset_captioned image count matches current panel count")
        else:
            collector.fail(
                f"dataset_captioned image count ({len(captioned_images)}) matches current panel count ({len(panel_images)})"
            )


def _validate_dataset(project_dir: Path, project_data: dict[str, Any] | None, collector: ValidationCollector) -> None:
    captioned_dir = project_dir / "dataset_captioned"
    image_paths = [
        path
        for path in sorted(captioned_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    unsupported_images = [
        path
        for path in sorted(captioned_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS and path.suffix.lower() != ".txt"
    ]

    if image_paths:
        collector.pass_(f"dataset_captioned has {len(image_paths)} images")
    else:
        collector.fail("dataset_captioned has at least 1 image")

    if unsupported_images:
        collector.fail(f"{len(unsupported_images)} unsupported files found in dataset_captioned")
    else:
        collector.pass_("dataset_captioned image formats are supported")

    trigger_word = str((project_data or {}).get("trigger_word") or "")
    missing_captions: list[Path] = []
    empty_captions: list[Path] = []
    missing_trigger: list[Path] = []
    duplicate_tag_files: list[Path] = []
    empty_tag_files: list[Path] = []

    for image_path in image_paths:
        caption_path = image_path.with_suffix(".txt")
        if not caption_path.exists():
            missing_captions.append(image_path)
            continue
        caption = caption_path.read_text(encoding="utf-8").strip()
        if not caption:
            empty_captions.append(caption_path)
            continue
        tags = _split_caption_tags(caption)
        if any(not tag for tag in tags):
            empty_tag_files.append(caption_path)
        non_empty_tags = [tag for tag in tags if tag]
        if trigger_word and (not non_empty_tags or non_empty_tags[0] != trigger_word):
            missing_trigger.append(caption_path)
        if _has_duplicate_tags(non_empty_tags):
            duplicate_tag_files.append(caption_path)

    if missing_captions:
        collector.fail(f"{len(missing_captions)} images are missing captions")
    else:
        collector.pass_("all images have matching captions")

    if empty_captions:
        collector.fail(f"{len(empty_captions)} caption files are empty")
    else:
        collector.pass_("all caption files are non-empty")

    if trigger_word:
        if missing_trigger:
            collector.fail(f"{len(missing_trigger)} captions do not start with trigger_word")
        else:
            collector.pass_("all captions start with trigger_word")
    else:
        collector.warn("trigger_word is empty, caption first-tag check skipped")

    if duplicate_tag_files:
        collector.fail(f"{len(duplicate_tag_files)} captions contain duplicate tags")
    else:
        collector.pass_("captions do not contain duplicate tags")

    if empty_tag_files:
        collector.fail(f"{len(empty_tag_files)} captions contain empty tags")
    else:
        collector.pass_("captions do not contain empty tags")


def _validate_training_config(project_dir: Path, collector: ValidationCollector) -> None:
    config_path = project_dir / "train_config" / "config.toml"
    command_path = project_dir / "train_config" / "train_command.txt"
    config: dict[str, Any] | None = None

    if config_path.exists():
        collector.pass_("train_config/config.toml exists")
        try:
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
            collector.pass_("train_config/config.toml is valid TOML")
        except Exception as exc:
            collector.fail(f"train_config/config.toml is valid TOML ({exc})")
    else:
        collector.fail("train_config/config.toml exists")

    if command_path.exists():
        command = command_path.read_text(encoding="utf-8-sig").strip()
        if command:
            collector.pass_("train_config/train_command.txt is non-empty")
        else:
            collector.fail("train_config/train_command.txt is non-empty")
    else:
        command = ""
        collector.fail("train_config/train_command.txt exists")

    if config is None:
        return

    expected_train_data_dir = project_dir / "dataset_captioned"
    expected_output_dir = project_dir / "output_lora"
    if _path_points_to(str(config.get("train_data_dir") or ""), expected_train_data_dir):
        collector.pass_("config.toml train_data_dir points to dataset_captioned")
    else:
        collector.fail("config.toml train_data_dir points to dataset_captioned")

    if _path_points_to(str(config.get("output_dir") or ""), expected_output_dir):
        collector.pass_("config.toml output_dir points to output_lora")
    else:
        collector.fail("config.toml output_dir points to output_lora")

    if config.get("caption_extension") == ".txt":
        collector.pass_('config.toml caption_extension is ".txt"')
    else:
        collector.fail('config.toml caption_extension is ".txt"')

    if command and _path_needs_quotes(config_path.resolve()):
        if _path_is_quoted_in_command(config_path.resolve(), command):
            collector.pass_("train_command.txt quotes Windows path with spaces")
        else:
            collector.fail("train_command.txt quotes Windows path with spaces")
    elif command:
        collector.pass_("train_command.txt has no unquoted space-sensitive config path")


def _validate_manga_pipeline(project_dir: Path, project_data: dict[str, Any] | None, collector: ValidationCollector) -> None:
    if not project_data or not project_data.get("manga_pipeline_enabled"):
        return

    accepted_dir = project_dir / "dataset_panels_accepted"
    raw_dir = project_dir / "dataset_panels_raw"
    cleaned_dir = project_dir / "dataset_panels_cleaned"
    needs_review_dir = project_dir / "dataset_panels_needs_review"
    captioned_dir = project_dir / "dataset_captioned"
    quality_report_path = project_dir / "report" / "panel_quality_report.json"
    accepted_images = list_supported_images(accepted_dir)
    captioned_images = list_supported_images(captioned_dir)

    if quality_report_path.exists():
        quality_report, error = _read_json(quality_report_path)
        if error:
            collector.fail(f"panel_quality_report.json is valid JSON ({error})")
            quality_report = None
        else:
            collector.pass_("panel_quality_report.json exists and is valid JSON")
    else:
        collector.fail("manga_pipeline_enabled=true requires panel_quality_report.json")
        quality_report = None

    if accepted_images:
        collector.pass_(f"dataset_panels_accepted has {len(accepted_images)} images")
    else:
        collector.fail("dataset_panels_accepted is not empty")

    accepted_names = {path.name for path in accepted_images}
    captioned_names = {path.name for path in captioned_images}
    if captioned_images and captioned_names.issubset(accepted_names):
        collector.pass_("dataset_captioned images come from dataset_panels_accepted")
    elif captioned_images:
        collector.fail("dataset_captioned images come from dataset_panels_accepted")

    raw_names = {path.name for path in list_supported_images(raw_dir)}
    cleaned_names = {path.name for path in list_supported_images(cleaned_dir)}
    needs_review_names = {path.name for path in list_supported_images(needs_review_dir)}
    if (captioned_names & raw_names) - accepted_names:
        collector.fail("dataset_panels_raw images are not directly captioned")
    else:
        collector.pass_("dataset_panels_raw images are not directly captioned")
    if (captioned_names & cleaned_names) - accepted_names:
        collector.fail("dataset_panels_cleaned images are not directly captioned before quality gate")
    else:
        collector.pass_("dataset_panels_cleaned images are not directly captioned before quality gate")
    if captioned_names & needs_review_names:
        collector.fail("dataset_panels_needs_review images are not captioned")
    else:
        collector.pass_("dataset_panels_needs_review images are not captioned")

    if quality_report:
        fallback_accepted = [
            item for item in quality_report.get("items", [])
            if isinstance(item, dict)
            and item.get("decision") == "accepted"
            and (item.get("detector_backend") == "opencv_fallback" or item.get("metadata", {}).get("is_opencv_fallback"))
        ]
        if fallback_accepted:
            collector.fail("opencv_fallback panels are not accepted or captioned")
        else:
            collector.pass_("opencv_fallback panels are not accepted or captioned")

    sheet_dir = project_dir / "report" / "contact_sheets"
    required_sheets = ["accepted_sheet_001.jpg", "needs_review_sheet_001.jpg", "rejected_sheet_001.jpg"]
    missing_sheets = [sheet for sheet in required_sheets if not (sheet_dir / sheet).exists()]
    if missing_sheets:
        collector.fail("contact sheets exist for accepted, needs_review, and rejected")
    else:
        collector.pass_("contact sheets exist for accepted, needs_review, and rejected")

    if captioned_images and len(captioned_images) == len(accepted_images):
        collector.pass_("caption count matches accepted panel count")
    elif captioned_images:
        collector.fail("caption count matches accepted panel count")

    duplicates = find_near_duplicates(accepted_images, threshold=0)
    if duplicates:
        collector.fail("accepted panels contain no duplicate images")
    else:
        collector.pass_("accepted panels contain no duplicate images")

    too_small = []
    for image_path in accepted_images:
        image = open_image_safe(image_path)
        if image is None or min(image.size) < 384:
            too_small.append(image_path)
    if too_small:
        collector.fail("accepted panels have min_short_side >= 384")
    else:
        collector.pass_("accepted panels have min_short_side >= 384")

    needs_review_count = int(project_data.get("image_count_panels_needs_review") or len(list_supported_images(needs_review_dir)))
    accepted_count = int(project_data.get("image_count_panels_accepted") or len(accepted_images))
    raw_count = int(project_data.get("image_count_panels_raw") or len(list_supported_images(raw_dir)))
    rejected_count = 0
    if quality_report:
        rejected_count = sum(1 for item in quality_report.get("items", []) if isinstance(item, dict) and item.get("decision") == "rejected")
    if needs_review_count > accepted_count * 0.5:
        collector.warn("needs_review count exceeds 50% of accepted count")
    if raw_count and rejected_count > raw_count * 0.7:
        collector.warn("rejected count exceeds 70% of raw panels")
    fallback_count = int(project_data.get("fallback_panel_count") or 0)
    if fallback_count:
        collector.warn("fallback_panel_count > 0")
    if project_data.get("panel_detector") != "magi":
        collector.warn("Magi not configured or not used; fallback/non-Magi detector in use")
    if project_data.get("text_cleaner") != "panelcleaner":
        collector.warn("PanelCleaner not configured or not used; noop cleaner may be in use")
    if project_data.get("captioner") != "wd14":
        collector.warn("WD14 not configured or not used; template/other captioner may be in use")


def _validate_stage5(project_dir: Path, project_data: dict[str, Any] | None, collector: ValidationCollector) -> None:
    if not project_data:
        return
    current_stage = str(project_data.get("current_stage") or "")
    stage5_stages = {"sample_config_generated", "sample_dry_run", "sampled", "sample_failed", "report_generated"}
    report_dir = project_dir / "report"
    stage5_file_exists = any(
        (report_dir / name).exists()
        for name in ["sample_config.json", "sample_prompts.txt", "sampling_report.json", "recommended_usage.txt", "index.html"]
    )
    if current_stage not in stage5_stages and not stage5_file_exists:
        return

    base_model_type = normalize_base_model_type(str(project_data.get("base_model_type") or ""))
    if base_model_type:
        collector.pass_(f"base_model_type is set ({base_model_type})")
    else:
        collector.fail("base_model_type is set")

    sample_config_path = report_dir / "sample_config.json"
    sample_config: dict[str, Any] | None = None
    if sample_config_path.exists():
        sample_config, error = _read_json(sample_config_path)
        if error:
            collector.fail(f"sample_config.json is valid JSON ({error})")
            sample_config = None
        else:
            collector.pass_("sample_config.json exists and is valid JSON")
    else:
        collector.fail("sample_config.json exists")

    prompts_path = report_dir / "sample_prompts.txt"
    if prompts_path.exists() and prompts_path.read_text(encoding="utf-8").strip():
        collector.pass_("sample_prompts.txt exists")
    else:
        collector.fail("sample_prompts.txt exists")

    sampling_report_path = report_dir / "sampling_report.json"
    sampling_report: dict[str, Any] | None = None
    if sampling_report_path.exists():
        sampling_report, error = _read_json(sampling_report_path)
        if error:
            collector.fail(f"sampling_report.json is valid JSON ({error})")
            sampling_report = None
        else:
            collector.pass_("sampling_report.json exists and is valid JSON")
    else:
        collector.fail("sampling_report.json exists")

    recommended_usage_path = report_dir / "recommended_usage.txt"
    if recommended_usage_path.exists() and recommended_usage_path.read_text(encoding="utf-8").strip():
        collector.pass_("recommended_usage.txt exists")
    else:
        collector.fail("recommended_usage.txt exists")

    index_path = report_dir / "index.html"
    if index_path.exists() and index_path.read_text(encoding="utf-8").strip():
        collector.pass_("index.html exists")
    else:
        collector.fail("index.html exists")

    if sample_config:
        prompts = sample_config.get("prompts")
        if isinstance(prompts, list) and len(prompts) >= 8:
            collector.pass_("sample_config.json has at least 8 prompts")
        else:
            collector.fail("sample_config.json has at least 8 prompts")
            prompts = []

        trigger_word = str(project_data.get("trigger_word") or sample_config.get("trigger_word") or "")
        if trigger_word:
            missing_trigger = [
                prompt for prompt in prompts
                if isinstance(prompt, dict) and trigger_word not in str(prompt.get("positive") or "")
            ]
            if missing_trigger:
                collector.fail("trigger_word appears in every positive sample prompt")
            else:
                collector.pass_("trigger_word appears in every positive sample prompt")
        else:
            collector.fail("trigger_word exists for sample prompts")

        empty_negative = [
            prompt for prompt in prompts
            if isinstance(prompt, dict) and not str(prompt.get("negative") or "").strip()
        ]
        if empty_negative:
            collector.fail("negative prompt is not empty for all sample prompts")
        else:
            collector.pass_("negative prompt is not empty for all sample prompts")

        lora_files = sample_config.get("lora_files") if isinstance(sample_config.get("lora_files"), list) else []
        if not lora_files or all(isinstance(item, dict) and item.get("mock") for item in lora_files):
            collector.warn("no real LoRA checkpoint found")

    if sampling_report:
        backend = str(sampling_report.get("backend") or "")
        if backend == "dry-run":
            collector.warn("dry-run backend selected")
            real_generated = bool(sampling_report.get("real_images_generated"))
            generated_count = int(sampling_report.get("sample_count_generated") or 0)
            if not real_generated and generated_count == 0:
                collector.pass_("dry-run backend did not claim real generated images")
            else:
                collector.fail("dry-run backend did not claim real generated images")
        elif backend:
            collector.pass_(f"sampling backend selected ({backend})")

    real_checkpoints = [
        path for path in (project_dir / "output_lora").rglob("*")
        if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES
    ]
    if not real_checkpoints:
        collector.warn("output_lora has no real LoRA checkpoint")

    config_path = project_dir / "train_config" / "config.toml"
    if config_path.exists():
        try:
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config = {}
        if not str(config.get("pretrained_model_name_or_path") or config.get("base_model_path") or "").strip():
            collector.warn("base model path not configured")
    else:
        collector.warn("base model path not configured")


def validate_project(project_dir: Path) -> ValidationResult:
    project_path = project_dir.expanduser().resolve()
    collector = ValidationCollector()
    _validate_structure(project_path, collector)
    project_data = _validate_project_json(project_path, collector)
    _validate_reports(project_path, collector)
    _validate_panel_split(project_path, project_data, collector)
    _validate_dataset(project_path, project_data, collector)
    _validate_training_config(project_path, collector)
    _validate_manga_pipeline(project_path, project_data, collector)
    _validate_stage5(project_path, project_data, collector)
    return ValidationResult(project_dir=project_path, items=collector.items)
