# LoraOneRoad

LoraOneRoad is a local-first MVP pipeline for preparing LoRA training projects on Windows.

Current MVP scope:

- Create a project directory with a stable layout.
- Save project state to `project.json`.
- Read basic YAML/TOML configuration.
- Scan source files into `input_raw/` without deleting originals.
- Clean supported images into `dataset_clean/`.
- Copy rejected images into categorized `rejected/` folders.
- Deduplicate `dataset_clean/` with perceptual hashing.
- Prepare `dataset_captioned/` with copy, resize, or center-crop modes.
- Generate one `.txt` caption sidecar per training image.
- Generate `train_config/config.toml` and `train_config/train_command.txt`.
- Generate dry-run sample configs, sample plans, and training reports.
- Generate an HTML report and recommended usage notes.
- Write logs and JSON reports.
- Provide CLI commands for the planned pipeline.

Training is intentionally dry-run friendly. The project is designed to call external training backends such as `sd-scripts` or `kohya_ss` later instead of implementing LoRA training from scratch.

## Install

Python 3.10+ is required.

```powershell
cd C:\Users\Administrator\Documents\lora\LoraOneRoad
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## CLI Usage

Create a project:

```powershell
lora-one-road init --project-name my_char --input-dir "D:/images" --output-dir "D:/LoraProjects"
```

Open the desktop GUI:

```powershell
lora-one-road gui
```

or:

```powershell
lora-one-road-gui
```

From a fresh PowerShell without installing the package, run it from the project root:

```powershell
cd C:\Users\Administrator\Documents\lora\LoraOneRoad
python -m lora_one_road.cli gui
```

For double-click startup on Windows, use:

```text
scripts/start_gui.bat
```

To make `lora-one-road gui` work from any folder, install the project in editable mode:

```powershell
cd C:\Users\Administrator\Documents\lora\LoraOneRoad
python -m pip install -e .
```

The desktop MVP includes pages for project creation, cleaning results, caption preview and batch editing, training config, training logs, sample comparison reports, and LoRA export.

Scan images:

```powershell
lora-one-road scan --project "D:/LoraProjects/my_char"
```

Clean images:

```powershell
lora-one-road clean --project "D:/LoraProjects/my_char" --min-short-side 512 --blur-threshold 80
```

Deduplicate clean images:

```powershell
lora-one-road dedupe --project "D:/LoraProjects/my_char" --hash-threshold 6
```

Prepare the training dataset folder:

```powershell
lora-one-road prepare-dataset --project "D:/LoraProjects/my_char" --mode copy --trigger-word mychar_v1 --train-type character
```

Generate captions:

```powershell
lora-one-road caption --project "D:/LoraProjects/my_char" --trigger-word mychar_v1 --train-type character --caption-mode template
```

## Manga Dataset Flow

For manga pages or webtoon-style long images, split pages into panels before preparing captions:

```powershell
lora-one-road init --project-name test_manga --input-dir "D:/manga_pages" --output-dir "D:/LoraProjects"
lora-one-road scan --project "D:/LoraProjects/test_manga"
lora-one-road clean --project "D:/LoraProjects/test_manga"
lora-one-road split-panels --project "D:/LoraProjects/test_manga" --mode panel
lora-one-road dedupe --project "D:/LoraProjects/test_manga" --source panels
lora-one-road prepare-dataset --project "D:/LoraProjects/test_manga" --mode copy --trigger-word manga_v1 --train-type character
lora-one-road caption --project "D:/LoraProjects/test_manga" --trigger-word manga_v1 --train-type character --caption-mode template
lora-one-road make-config --project "D:/LoraProjects/test_manga" --preset sdxl_character
lora-one-road train --project "D:/LoraProjects/test_manga" --dry-run
```

Panel splitting modes:

```text
panel  - detect likely manga panels with OpenCV contours
strip  - slice long vertical comics by height
tile   - fixed sliding-window crops
none   - copy each source image as one panel-like crop
```

Panel outputs:

```text
dataset_panels/
rejected/panel_too_small/
rejected/panel_blank/
rejected/panel_bad_aspect/
rejected/panel_detection_failed/
report/panel_split_report.json
```

## Recommended Manga Pipeline

The recommended manga pipeline is now built around external specialist tools plus a local quality gate:

- Pillow, NumPy, OpenCV, and imagehash are local base dependencies.
- OpenCV fallback is not the recommended panel detector. It is only a fallback/review tool.
- Magi, PanelCleaner, and WD14 are external tools. Install and configure them yourself before running the real pipeline.
- Only `dataset_panels_accepted/` is allowed to enter training.
- `dataset_panels_raw/`, `dataset_panels_cleaned/`, and `dataset_panels_needs_review/` are not automatically trained.
- Contact sheets should be reviewed by a human before training.
- If `validate` reports any `FAIL`, do not train.

Reset generated manga artifacts without deleting `input_raw/` or `dataset_clean/`:

```powershell
lora-one-road reset-stage --project "D:/LoraProjects/test_manga" --stage manga
```

Plan the external-tool workflow without running Magi, PanelCleaner, or WD14:

```powershell
lora-one-road manga-build-dataset --project "D:/LoraProjects/test_manga" --panel-detector magi --text-cleaner panelcleaner --captioner wd14 --quality strict --dry-run
```

Run the local/adapter workflow after tools are configured:

```powershell
lora-one-road manga-build-dataset --project "D:/LoraProjects/test_manga" --panel-detector magi --text-cleaner panelcleaner --captioner wd14 --quality strict --execute
```

Validate before training:

```powershell
lora-one-road validate --project "D:/LoraProjects/test_manga"
```

New manga pipeline outputs:

```text
dataset_panels_raw/
dataset_panels_cleaned/
dataset_panels_accepted/
dataset_panels_needs_review/
report/manga_build_plan.json
report/panel_detection_report.json
report/text_cleaning_report.json
report/panel_quality_report.json
report/dedupe_report.json
report/contact_sheets/
```

Caption options:

```powershell
lora-one-road caption --project "D:/LoraProjects/my_char" --trigger-word mychar_v1 --caption-mode filename --append-tags "high quality, detailed" --remove-tags "bad, lowres" --replace-tags "replace_tags.yaml"
```

Generate training config:

```powershell
lora-one-road make-config --project "D:/LoraProjects/my_char" --preset sdxl_character --base-model-path "D:/models/sdxl.safetensors" --output-name mychar_v1
```

Preview the training command:

```powershell
lora-one-road train --project "D:/LoraProjects/my_char" --dry-run
```

Execute the generated external command:

```powershell
lora-one-road train --project "D:/LoraProjects/my_char" --execute
```

Training output is streamed to the console and appended to:

```text
logs/train.log
```

If training fails or is interrupted, an error report is written to:

```text
report/error_report.json
```

Generate Stage 5 sample config for checkpoints:

```powershell
lora-one-road make-sample-config --project "D:/LoraProjects/my_char" --base-model-type illustrious
```

`ill` is accepted as an alias and is normalized internally to `illustrious`.

Run dry-run sampling:

```powershell
lora-one-road sample --project "D:/LoraProjects/my_char" --backend dry-run
```

Generate HTML report and recommended usage:

```powershell
lora-one-road report --project "D:/LoraProjects/my_char"
```

Run all Stage 5 checks for an existing project:

```powershell
lora-one-road test-stage5 --project "D:/LoraProjects/my_char" --base-model-type illustrious
```

## Stage Validation

Before moving to the next development or training stage, validate the generated project:

```powershell
lora-one-road validate --project "D:/LoraProjects/test_char"
```

You can also run the standalone script:

```powershell
python scripts/validate_project.py --project "D:/LoraProjects/test_char"
```

The validator prints `[PASS]`, `[WARN]`, and `[FAIL]` lines. It exits with code `1` if any failure is found, and exits with code `0` when there are only passes and warnings.

Stage 5 sampling/report outputs:

```text
report/sample_config.json
report/sample_prompts.txt
report/sampling_report.json
report/index.html
report/recommended_usage.txt
```

Manual Stage 5 test commands:

```powershell
lora-one-road validate ^
  --project "C:\Users\Administrator\Documents\lora\LoraOneRoad\validation_runs\picture_1_manga_arch_test"

lora-one-road test-stage5 ^
  --project "C:\Users\Administrator\Documents\lora\LoraOneRoad\validation_runs\picture_1_manga_arch_test" ^
  --base-model-type illustrious

lora-one-road make-sample-config ^
  --project "C:\Users\Administrator\Documents\lora\LoraOneRoad\validation_runs\picture_1_manga_arch_test" ^
  --base-model-type ill

lora-one-road sample ^
  --project "C:\Users\Administrator\Documents\lora\LoraOneRoad\validation_runs\picture_1_manga_arch_test" ^
  --backend dry-run

lora-one-road report ^
  --project "C:\Users\Administrator\Documents\lora\LoraOneRoad\validation_runs\picture_1_manga_arch_test"
```

Dry-run sampling never creates fake images or fake `.safetensors` files. If no real LoRA checkpoint exists in `output_lora/`, `sample_config.json` contains a mock JSON entry and `validate` reports a warning.

Supported training config fields include:

```text
network_dim
network_alpha
unet_lr
text_encoder_lr
resolution
batch_size
epochs
save_every_n_epochs
mixed_precision
optimizer
base_model_path
output_name
```

Other planned commands are available as CLI entries:

```powershell
lora-one-road run-all --project "D:/LoraProjects/my_char" --preset sdxl_character --trigger-word mychar_v1 --dry-run
```

In this MVP step, `init`, `scan`, `clean`, `dedupe`, `prepare-dataset`, `caption`, `make-config`, `train`, `sample`, and `report` perform real pipeline work. Training still depends on an external backend such as `sd-scripts` or `kohya_ss`; image sampling is dry-run only until WebUI/ComfyUI API integration is added.

## Project Layout

Each project contains:

```text
input_raw/
dataset_clean/
dataset_captioned/
rejected/
  corrupted/
  too_small/
  blurry/
  duplicate/
  unsupported/
train_config/
logs/
samples/
output_lora/
report/
project.json
```

Reports are written to:

```text
report/scan_report.json
report/clean_report.json
report/duplicate_report.json
report/panel_split_report.json
report/crop_report.json
report/caption_report.json
samples/sample_config.json
report/index.html
report/recommended_usage.txt
```

## Tests

```powershell
cd C:\Users\Administrator\Documents\lora\LoraOneRoad
pytest
```
