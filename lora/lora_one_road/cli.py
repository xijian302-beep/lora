from __future__ import annotations

from pathlib import Path
import shutil
from typing import Optional

import typer

from lora_one_road.logger import setup_logging
from lora_one_road.modules.captioner import caption_project_images, load_replace_tags, split_tags
from lora_one_road.modules.cleaner import clean_project_images
from lora_one_road.modules.cropper import prepare_dataset_images
from lora_one_road.modules.deduper import dedupe_project_images
from lora_one_road.modules.manga_splitter import split_project_panels
from lora_one_road.modules.manga_builder import manga_build_dataset
from lora_one_road.modules.reporter import generate_project_report
from lora_one_road.modules.sampler import generate_sample_config, normalize_base_model_type, run_sampling
from lora_one_road.modules.scanner import scan_project_images
from lora_one_road.modules.trainer_config import generate_training_config
from lora_one_road.modules.trainer_runner import run_training
from lora_one_road.modules.validator import validate_project
from lora_one_road.project import create_project, load_project
from lora_one_road.utils.file_utils import normalize_path
from lora_one_road.utils.panel_utils import list_supported_images

app = typer.Typer(
    name="lora-one-road",
    help="Local LoRA preparation and training pipeline.",
    no_args_is_help=True,
)


@app.command()
def gui() -> None:
    """Open the local desktop GUI."""
    from lora_one_road.gui import main as gui_main

    gui_main()


@app.command()
def init(
    project_name: str = typer.Option(..., "--project-name", help="Project folder name."),
    input_dir: Path = typer.Option(..., "--input-dir", help="Folder containing original images."),
    output_dir: Path = typer.Option(..., "--output-dir", help="Parent folder for LoRA projects."),
    train_type: str = typer.Option("lora", "--train-type", help="Training type metadata."),
    base_model_type: str = typer.Option("sdxl", "--base-model-type", help="Base model type metadata."),
) -> None:
    """Create a LoraOneRoad project."""
    project = create_project(
        project_name=project_name,
        input_dir=normalize_path(input_dir),
        output_dir=normalize_path(output_dir),
        train_type=train_type,
        base_model_type=base_model_type,
    )
    setup_logging(project.project_dir / "logs")
    typer.echo(f"Project created: {project.project_dir}")


@app.command()
def scan(
    project: Path = typer.Option(..., "--project", help="Project directory."),
) -> None:
    """Scan input images and write scan report."""
    project_path = normalize_path(project)
    project_state = load_project(project_path)
    setup_logging(project_state.project_dir / "logs")
    result = scan_project_images(project_state)
    typer.echo(f"Scanned {result.total_files} files, found {result.image_count} supported images.")
    typer.echo(f"Report: {result.report_path}")


@app.command()
def clean(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    min_short_side: int = typer.Option(512, "--min-short-side", help="Reject images with a shorter side below this."),
    blur_threshold: float = typer.Option(80.0, "--blur-threshold", help="Reject images below this Laplacian variance."),
) -> None:
    """Clean raw images into dataset_clean and rejected folders."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = clean_project_images(project_state, min_short_side=min_short_side, blur_threshold=blur_threshold)
    typer.echo(f"Cleaned {result.total_files} files, accepted {result.accepted_count}.")
    typer.echo(f"Rejected: {result.rejected_counts}")
    typer.echo(f"Report: {result.report_path}")


@app.command()
def dedupe(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    hash_threshold: int = typer.Option(6, "--hash-threshold", help="Maximum perceptual hash distance for duplicates."),
    source: Optional[str] = typer.Option(None, "--source", help="clean, panels, or captioned. Defaults to panels when available."),
) -> None:
    """Remove duplicate images from a generated dataset stage."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = dedupe_project_images(
        project_state,
        hash_threshold=hash_threshold,
        source=source,  # type: ignore[arg-type]
    )
    typer.echo(
        f"Deduped {result.total_files} files from {result.source}, "
        f"kept {result.kept_count}, duplicates {result.duplicate_count}."
    )
    typer.echo(f"Report: {result.report_path}")


@app.command("split-panels")
def split_panels(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    mode: str = typer.Option("panel", "--mode", help="panel, strip, tile, or none."),
    input_stage: str = typer.Option("clean", "--input-stage", help="clean or raw."),
    min_panel_area_ratio: float = typer.Option(0.03, "--min-panel-area-ratio", help="Minimum panel/page area ratio."),
    max_panel_area_ratio: float = typer.Option(0.95, "--max-panel-area-ratio", help="Maximum panel/page area ratio."),
    min_short_side: int = typer.Option(256, "--min-short-side", help="Minimum panel short side."),
    padding: int = typer.Option(8, "--padding", help="Padding around detected panel bbox."),
    target_height: int = typer.Option(1024, "--target-height", help="Strip mode target height."),
    tile_width: int = typer.Option(1024, "--tile-width", help="Tile mode width."),
    tile_height: int = typer.Option(1024, "--tile-height", help="Tile mode height."),
    overlap: int = typer.Option(128, "--overlap", help="Strip/tile overlap."),
    fallback_to_tile: bool = typer.Option(True, "--fallback-to-tile/--no-fallback-to-tile", help="Use tile mode if panel detection finds no accepted panels."),
) -> None:
    """Split manga pages into training panels."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = split_project_panels(
        project_state,
        mode=mode,  # type: ignore[arg-type]
        input_stage=input_stage,  # type: ignore[arg-type]
        min_panel_area_ratio=min_panel_area_ratio,
        max_panel_area_ratio=max_panel_area_ratio,
        min_short_side=min_short_side,
        padding=padding,
        target_height=target_height,
        tile_width=tile_width,
        tile_height=tile_height,
        overlap=overlap,
        fallback_to_tile=fallback_to_tile,
    )
    typer.echo(
        f"Split {result.total_source_images} images into {result.total_panels_accepted} panels "
        f"({result.total_panels_rejected} rejected)."
    )
    typer.echo(f"Report: {result.report_path}")


@app.command("prepare-dataset")
def prepare_dataset(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    mode: str = typer.Option("copy", "--mode", help="copy, resize, or center_crop."),
    trigger_word: str = typer.Option("", "--trigger-word", help="LoRA trigger word to store in project.json."),
    train_type: str = typer.Option("character", "--train-type", help="Training type metadata."),
    target_short_side: Optional[int] = typer.Option(None, "--target-short-side", help="Resize target short side."),
    center_crop_size: Optional[int] = typer.Option(None, "--center-crop-size", help="Center crop size."),
) -> None:
    """Prepare dataset_captioned images from dataset_clean."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    project_state.trigger_word = trigger_word
    project_state.train_type = train_type
    project_state.save()
    result = prepare_dataset_images(
        project_state,
        mode=mode,  # type: ignore[arg-type]
        target_short_side=target_short_side,
        center_crop_size=center_crop_size,
    )
    typer.echo(f"Prepared {result.output_count} images with mode={result.mode}.")
    typer.echo(f"Report: {result.report_path}")


@app.command()
def caption(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    trigger_word: str = typer.Option(..., "--trigger-word", help="LoRA trigger word."),
    train_type: str = typer.Option("character", "--train-type", help="character, anime_character, style, or object."),
    caption_mode: str = typer.Option("template", "--caption-mode", help="template, filename, sidecar, or wd14."),
    append_tags: str = typer.Option("", "--append-tags", help="Comma-separated tags to append."),
    remove_tags: str = typer.Option("", "--remove-tags", help="Comma-separated tags to remove."),
    replace_tags: Optional[Path] = typer.Option(None, "--replace-tags", help="YAML mapping of tag replacements."),
) -> None:
    """Create one caption .txt file per image in dataset_captioned."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    replace_map = load_replace_tags(normalize_path(replace_tags)) if replace_tags else {}
    result = caption_project_images(
        project_state,
        trigger_word=trigger_word,
        train_type=train_type,
        caption_mode=caption_mode,  # type: ignore[arg-type]
        append_tags=split_tags(append_tags),
        remove_tags=split_tags(remove_tags),
        replace_tags=replace_map,
    )
    typer.echo(f"Captioned {result.caption_count} images with mode={result.caption_mode}.")
    typer.echo(f"Report: {result.report_path}")


@app.command("make-config")
def make_config(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    preset: str = typer.Option(..., "--preset", help="Preset name, for example sdxl_character."),
    network_dim: Optional[int] = typer.Option(None, "--network-dim", help="LoRA network dimension."),
    network_alpha: Optional[int] = typer.Option(None, "--network-alpha", help="LoRA network alpha."),
    unet_lr: Optional[float] = typer.Option(None, "--unet-lr", help="UNet learning rate."),
    text_encoder_lr: Optional[float] = typer.Option(None, "--text-encoder-lr", help="Text encoder learning rate."),
    resolution: Optional[int] = typer.Option(None, "--resolution", help="Training resolution."),
    batch_size: Optional[int] = typer.Option(None, "--batch-size", help="Training batch size."),
    epochs: Optional[int] = typer.Option(None, "--epochs", help="Max training epochs."),
    save_every_n_epochs: Optional[int] = typer.Option(None, "--save-every-n-epochs", help="Checkpoint interval."),
    mixed_precision: Optional[str] = typer.Option(None, "--mixed-precision", help="fp16, bf16, or no."),
    optimizer: Optional[str] = typer.Option(None, "--optimizer", help="Optimizer name."),
    base_model_path: Optional[Path] = typer.Option(None, "--base-model-path", help="Base model checkpoint path."),
    output_name: Optional[str] = typer.Option(None, "--output-name", help="Output LoRA name."),
) -> None:
    """Generate train_config/config.toml and train_config/train_command.txt."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    overrides = {
        "network_dim": network_dim,
        "network_alpha": network_alpha,
        "unet_lr": unet_lr,
        "text_encoder_lr": text_encoder_lr,
        "resolution": resolution,
        "batch_size": batch_size,
        "epochs": epochs,
        "save_every_n_epochs": save_every_n_epochs,
        "mixed_precision": mixed_precision,
        "optimizer": optimizer,
        "base_model_path": str(normalize_path(base_model_path)) if base_model_path else None,
        "output_name": output_name,
    }
    result = generate_training_config(project_state, preset_name=preset, overrides=overrides)
    typer.echo(f"Config: {result.config_path}")
    typer.echo(f"Command: {result.command_path}")


@app.command()
def train(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Show command without executing by default."),
) -> None:
    """Preview or execute the generated external training command."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = run_training(project_state, dry_run=dry_run, output_callback=typer.echo)
    if result.status == "dry_run":
        typer.echo(f"Dry-run command loaded from project. Log path: {result.log_path}")
    elif result.status == "succeeded":
        typer.echo(f"Training succeeded. Log: {result.log_path}")
    elif result.status == "interrupted":
        typer.echo(f"Training interrupted. Error report: {result.error_report_path}")
        raise typer.Exit(code=130)
    else:
        typer.echo(f"Training failed. Error report: {result.error_report_path}")
        raise typer.Exit(code=result.return_code or 1)


@app.command("make-sample-config")
def make_sample_config(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    base_model_type: str = typer.Option("illustrious", "--base-model-type", help="Base model type. ill is an alias for illustrious."),
    backend: str = typer.Option("dry-run", "--backend", help="dry-run, webui, or comfyui."),
) -> None:
    """Generate report/sample_config.json and report/sample_prompts.txt."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = generate_sample_config(
        project_state,
        base_model_type=base_model_type,
        backend=backend,  # type: ignore[arg-type]
        dry_run=backend == "dry-run",
    )
    typer.echo(f"Sample config: {result.config_path}")
    typer.echo(f"Sample prompts: {result.prompts_path}")
    typer.echo(f"Base model type: {result.base_model_type}")
    typer.echo(f"Checkpoints: {len(result.checkpoints)}; prompts: {len(result.prompts)}")


@app.command()
def sample(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    backend: str = typer.Option("dry-run", "--backend", help="dry-run, webui, or comfyui."),
    api_url: str = typer.Option("", "--api-url", help="External API URL for webui/comfyui."),
) -> None:
    """Run the selected sample backend and write report/sampling_report.json."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = run_sampling(
        project_state,
        backend=backend,  # type: ignore[arg-type]
        api_url=api_url or None,
    )
    typer.echo(f"Sampling report: {result.report_path}")
    typer.echo(f"Backend: {result.backend}; status={result.status}; planned={result.sample_count_planned}; generated={result.sample_count_generated}")
    for warning in result.warnings:
        typer.echo(f"[WARN] {warning}")
    for error in result.errors:
        typer.echo(f"[FAIL] {error}")
    if result.errors:
        raise typer.Exit(code=1)


@app.command()
def report(project: Path = typer.Option(..., "--project", help="Project directory.")) -> None:
    """Generate HTML training report and recommended usage text."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = generate_project_report(project_state)
    typer.echo(f"HTML report: {result.html_report_path}")
    typer.echo(f"Recommended usage: {result.recommended_usage_path}")


@app.command("test-stage5")
def test_stage5(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    base_model_type: str = typer.Option("illustrious", "--base-model-type", help="Base model type. ill is an alias for illustrious."),
) -> None:
    """Run the Stage 5 dry-run sampling/report acceptance checks."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    captioned_count = len(list_supported_images(project_state.project_dir / "dataset_captioned"))
    typer.echo("Stage 5 test:")
    if not captioned_count:
        typer.echo("[FAIL] dataset_captioned found: 0 images")
        raise typer.Exit(code=1)
    typer.echo(f"[PASS] dataset_captioned found: {captioned_count} images")

    normalized = normalize_base_model_type(base_model_type)
    project_state.base_model_type = normalized
    project_state.save()
    typer.echo(f"[PASS] base_model_type: {normalized}")

    sample_config = generate_sample_config(project_state, base_model_type=normalized, backend="dry-run", dry_run=True)
    typer.echo("[PASS] sample_config.json generated")
    typer.echo("[PASS] sample_prompts.txt generated")
    sampling_report = run_sampling(project_state, backend="dry-run")
    if sampling_report.status == "ok":
        typer.echo("[PASS] sampling_report.json generated")
    else:
        typer.echo("[FAIL] sampling_report.json generated")
        raise typer.Exit(code=1)
    report_result = generate_project_report(load_project(project_state.project_dir))
    typer.echo("[PASS] recommended_usage.txt generated")
    typer.echo("[PASS] index.html generated")

    validation = validate_project(project_state.project_dir)
    if validation.fail_count:
        for line in validation.format_lines():
            if line.startswith("[FAIL]"):
                typer.echo(line)
        raise typer.Exit(code=1)
    if any(item.mock for item in sample_config.lora_files):
        typer.echo("[WARN] no real LoRA checkpoint found, dry-run only")
    typer.echo(f"HTML report: {report_result.html_report_path}")
    typer.echo(f"Stage 5 test completed: PASS/WARN/FAIL = {len(validation.items) - validation.warn_count - validation.fail_count}/{validation.warn_count}/{validation.fail_count}")


@app.command()
def validate(project: Path = typer.Option(..., "--project", help="Project directory.")) -> None:
    """Validate project readiness before the next pipeline stage."""
    result = validate_project(normalize_path(project))
    for line in result.format_lines():
        typer.echo(line)
    pass_count = len(result.items) - result.warn_count - result.fail_count
    typer.echo(f"Summary: PASS/WARN/FAIL = {pass_count}/{result.warn_count}/{result.fail_count}")
    if result.fail_count:
        raise typer.Exit(code=1)


@app.command("manga-build-dataset")
def manga_build_dataset_command(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    panel_detector: str = typer.Option("magi", "--panel-detector", help="magi, opencv-fallback, or none."),
    allow_panel_fallback: bool = typer.Option(False, "--allow-panel-fallback/--no-allow-panel-fallback", help="Allow OpenCV fallback when Magi is unavailable."),
    text_cleaner: str = typer.Option("panelcleaner", "--text-cleaner", help="panelcleaner or none."),
    captioner: str = typer.Option("wd14", "--captioner", help="wd14, template, filename, or sidecar."),
    quality: str = typer.Option("strict", "--quality", help="strict, balanced, or loose."),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Plan without running external tools by default."),
    generate_contact_sheet: bool = typer.Option(True, "--generate-contact-sheet/--no-generate-contact-sheet", help="Generate contact sheets."),
) -> None:
    """Build a manga dataset through detector, cleaner, quality gate, contact sheets, and captions."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    result = manga_build_dataset(
        project_state,
        panel_detector=panel_detector,  # type: ignore[arg-type]
        allow_panel_fallback=allow_panel_fallback,
        text_cleaner=text_cleaner,  # type: ignore[arg-type]
        captioner=captioner,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        dry_run=dry_run,
        generate_contact_sheet=generate_contact_sheet,
    )
    typer.echo(f"Manga build dry_run={result.dry_run}")
    typer.echo(
        "Pages={}; raw panels={}; accepted={}; needs_review={}; fallback={}".format(
            result.image_count_pages,
            result.image_count_panels_raw,
            result.image_count_panels_accepted,
            result.image_count_panels_needs_review,
            result.fallback_panel_count,
        )
    )
    for warning in result.warnings:
        typer.echo(f"[WARN] {warning}")
    for error in result.errors:
        typer.echo(f"[FAIL] {error}")
    if result.errors:
        raise typer.Exit(code=1)


@app.command("reset-stage")
def reset_stage(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    stage: str = typer.Option(..., "--stage", help="Stage to reset. Currently supports manga."),
) -> None:
    """Reset generated stage outputs without deleting user input or cleaned dataset."""
    if stage != "manga":
        raise typer.BadParameter("Only --stage manga is supported")
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    targets = [
        "dataset_panels_raw",
        "dataset_panels_cleaned",
        "dataset_panels_accepted",
        "dataset_panels_needs_review",
        "dataset_captioned",
        "report/manga_build_plan.json",
        "report/panel_detection_report.json",
        "report/text_cleaning_report.json",
        "report/panel_quality_report.json",
        "report/contact_sheets",
    ]
    for relative in targets:
        path = project_state.project_dir / relative
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    project_state.manga_pipeline_enabled = False
    project_state.image_count_panels_raw = 0
    project_state.image_count_panels_cleaned = 0
    project_state.image_count_panels_accepted = 0
    project_state.image_count_panels_needs_review = 0
    project_state.image_count_captioned = 0
    project_state.current_stage = "manga_reset"
    project_state.save()
    typer.echo("Manga stage reset complete.")


@app.command("run-all")
def run_all(
    project: Path = typer.Option(..., "--project", help="Project directory."),
    preset: str = typer.Option(..., "--preset", help="Training preset."),
    trigger_word: str = typer.Option(..., "--trigger-word", help="LoRA trigger word."),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Show command without executing by default."),
) -> None:
    """Run the currently implemented pipeline stages."""
    project_state = load_project(normalize_path(project))
    setup_logging(project_state.project_dir / "logs")
    scan_result = scan_project_images(project_state)
    clean_result = clean_project_images(project_state)
    dedupe_result = dedupe_project_images(project_state)
    prepare_result = prepare_dataset_images(project_state, mode="copy")
    caption_train_type = project_state.train_type if project_state.train_type != "lora" else "character"
    caption_result = caption_project_images(
        project_state,
        trigger_word=trigger_word,
        train_type=caption_train_type,
        caption_mode="template",
    )
    config_result = generate_training_config(project_state, preset_name=preset)
    train_result = run_training(project_state, dry_run=dry_run, output_callback=typer.echo)
    sample_result = generate_sample_config(project_state, dry_run=True)
    sampling_result = run_sampling(project_state, backend="dry-run")
    report_result = generate_project_report(project_state)
    typer.echo(f"run-all MVP completed scan: {scan_result.image_count} images.")
    typer.echo(
        "Clean accepted: "
        f"{clean_result.accepted_count}; dedupe kept: {dedupe_result.kept_count}; "
        f"prepared: {prepare_result.output_count}; captioned: {caption_result.caption_count}."
    )
    typer.echo(f"Training config: {config_result.config_path}")
    typer.echo(f"Training status: {train_result.status}. Preset={preset}, dry_run={dry_run}")
    typer.echo(f"Sample config: {sample_result.config_path}")
    typer.echo(f"Sampling report: {sampling_result.report_path}")
    typer.echo(f"HTML report: {report_result.html_report_path}")
    if train_result.status in {"failed", "interrupted"}:
        raise typer.Exit(code=train_result.return_code or 1)


def main(args: Optional[list[str]] = None) -> None:
    app(args=args)


if __name__ == "__main__":
    main()
