from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from lora_one_road.modules.text_cleaner.base import TextCleanResult
from lora_one_road.utils.external_tool import run_external_tool


class PanelCleanerAdapter:
    name = "panelcleaner"

    def __init__(self, config: dict[str, Any] | None = None, dry_run: bool = True) -> None:
        self.config = config or {}
        self.dry_run = dry_run
        self.last_command: list[str] = []

    @staticmethod
    def _wsl_distro_from_unc(path: str) -> str | None:
        normalized = path.replace("/", "\\")
        prefix = "\\\\wsl.localhost\\"
        if normalized.lower().startswith(prefix):
            rest = normalized[len(prefix) :]
            return rest.split("\\", 1)[0] if "\\" in rest else rest
        return None

    @classmethod
    def _to_wsl_tool_path(cls, path: str) -> str:
        stripped = path.strip()
        if stripped.startswith("/"):
            return stripped
        normalized = stripped.replace("/", "\\")
        prefix = "\\\\wsl.localhost\\"
        if normalized.lower().startswith(prefix):
            rest = normalized[len(prefix) :]
            parts = rest.split("\\", 1)
            return "/" + parts[1].replace("\\", "/") if len(parts) == 2 else "/"
        if len(stripped) >= 3 and stripped[1:3] in {":\\", ":/"}:
            drive = stripped[0].lower()
            tail = stripped[3:].replace("\\", "/")
            return f"/mnt/{drive}/{tail}"
        return stripped

    @staticmethod
    def _wsl_to_unc(distro: str, path: str) -> Path:
        clean_path = path.strip().replace("\\", "/").lstrip("/")
        return Path(f"\\\\wsl.localhost\\{distro}\\" + clean_path.replace("/", "\\"))

    def _is_wsl(self) -> bool:
        runner = str(self.config.get("runner") or "").lower()
        executable = str(self.config.get("executable") or "")
        python = str(self.config.get("python") or "")
        return runner == "wsl" or executable.startswith("/") or python.startswith("/") or executable.startswith("\\\\wsl") or python.startswith("\\\\wsl")

    def _wsl_distro(self) -> str:
        configured = str(self.config.get("distro") or "").strip()
        if configured:
            return configured
        for key in ("python", "executable"):
            distro = self._wsl_distro_from_unc(str(self.config.get(key) or ""))
            if distro:
                return distro
        return "Ubuntu-24.04"

    def _tool_exists(self) -> bool:
        executable_text = str(self.config.get("executable") or self.config.get("script") or "").strip()
        if not executable_text:
            return False
        if self._is_wsl():
            command = [
                "wsl.exe",
                "-d",
                self._wsl_distro(),
                "--",
                "sh",
                "-lc",
                f"test -x {self._shell_quote(self._to_wsl_tool_path(executable_text))}",
            ]
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            except Exception:
                return False
            return completed.returncode == 0
        return Path(executable_text).exists()

    @staticmethod
    def _shell_quote(value: str) -> str:
        return "'" + value.replace("'", "'\"'\"'") + "'"

    def build_command(self, image_path: Path, output_path: Path, mask_path: Path | None = None) -> list[str]:
        command = [str(self.config.get("executable") or ""), "--input", str(image_path), "--output", str(output_path)]
        if self.config.get("config_path"):
            command.extend(["--config", str(self.config["config_path"])])
        if mask_path is not None:
            command.extend(["--mask-output", str(mask_path)])
        return command

    def build_batch_command(self, input_dir: str | Path, output_dir: str | Path) -> list[str]:
        executable = str(self.config.get("executable") or self.config.get("script") or "")
        if self._is_wsl():
            command = [
                "wsl.exe",
                "-d",
                self._wsl_distro(),
                "--",
                self._to_wsl_tool_path(executable),
                "clean",
                str(input_dir).replace("\\", "/"),
                "--output_dir",
                str(output_dir).replace("\\", "/"),
                "--save-only-cleaned",
                "--hide-analytics",
            ]
        else:
            command = [executable, "clean", str(input_dir), "--output_dir", str(output_dir), "--save-only-cleaned", "--hide-analytics"]
        if self.config.get("profile"):
            command.extend(["--profile", str(self.config["profile"])])
        return command

    def _stage_for_wsl(self, image_paths: list[Path]) -> tuple[str, str, Path]:
        distro = self._wsl_distro()
        staging_root = str(self.config.get("staging_dir") or "/home/administrator/.cache/lora_one_road/panelcleaner_runs")
        run_id = f"{image_paths[0].parent.name}_{uuid4().hex[:10]}"
        wsl_run_dir = f"{staging_root.rstrip('/')}/{run_id}"
        wsl_input_dir = f"{wsl_run_dir}/input"
        wsl_output_dir = f"{wsl_run_dir}/output"
        unc_input_dir = self._wsl_to_unc(distro, wsl_input_dir)
        unc_output_dir = self._wsl_to_unc(distro, wsl_output_dir)
        unc_input_dir.mkdir(parents=True, exist_ok=True)
        unc_output_dir.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            shutil.copy2(image_path, unc_input_dir / image_path.name)
        return wsl_input_dir, wsl_output_dir, unc_output_dir

    @staticmethod
    def _find_cleaned_image(root: Path, original_name: str) -> Path | None:
        direct = root / original_name
        if direct.exists():
            return direct
        stem = Path(original_name).stem
        for candidate in root.rglob("*"):
            if (
                candidate.is_file()
                and (candidate.stem == stem or candidate.stem == f"{stem}_clean")
                and candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            ):
                return candidate
        return None

    @staticmethod
    def _index_cleaned_images(root: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for candidate in root.rglob("*"):
            if not candidate.is_file() or candidate.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            index.setdefault(candidate.stem, candidate)
            if candidate.stem.endswith("_clean"):
                index.setdefault(candidate.stem[: -len("_clean")], candidate)
        return index

    def clean_batch(self, image_paths: list[Path], output_dir: Path, mask_dir: Path | None = None) -> list[TextCleanResult]:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not image_paths:
            return []
        if self.dry_run:
            command = self.build_batch_command(image_paths[0].parent, output_dir)
            self.last_command = command
            return [
                TextCleanResult(path, None, None, self.name, False, ["dry-run: PanelCleaner command was not executed"], [], {"command": command})
                for path in image_paths
            ]
        if not self._tool_exists():
            return [TextCleanResult(path, None, None, self.name, False, [], ["PanelCleaner executable is not configured"], {}) for path in image_paths]

        parse_output_dir = output_dir
        if self._is_wsl() and self.config.get("use_staging", True):
            command_input_dir, command_output_dir, staged_output_dir = self._stage_for_wsl(image_paths)
            parse_output_dir = staged_output_dir
            command = self.build_batch_command(command_input_dir, command_output_dir)
        else:
            command = self.build_batch_command(image_paths[0].parent, output_dir)
        self.last_command = command
        result = run_external_tool(command, dry_run=False, timeout_seconds=int(self.config.get("timeout_seconds", 1800)))
        if result.errors:
            return [TextCleanResult(path, None, None, self.name, False, [], result.errors, {"command": command}) for path in image_paths]

        cleaned_index = self._index_cleaned_images(parse_output_dir)
        rows: list[TextCleanResult] = []
        for image_path in image_paths:
            cleaned = cleaned_index.get(image_path.stem)
            target = output_dir / image_path.name
            if cleaned is None:
                rows.append(TextCleanResult(image_path, None, None, self.name, False, [], ["PanelCleaner output image was not found"], {"command": command}))
                continue
            if str(cleaned) != str(target):
                shutil.copy2(cleaned, target)
            rows.append(TextCleanResult(image_path, target, None, self.name, True, [], [], {"command": command}))
        return rows

    def clean(self, image_path: Path, output_dir: Path, mask_dir: Path | None = None) -> TextCleanResult:
        if self._is_wsl():
            return self.clean_batch([image_path], output_dir, mask_dir)[0]
        output_dir.mkdir(parents=True, exist_ok=True)
        if mask_dir is not None:
            mask_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / image_path.name
        mask_path = (mask_dir / f"{image_path.stem}_mask.png") if mask_dir and self.config.get("save_mask", True) else None
        executable = Path(str(self.config.get("executable") or ""))
        command = self.build_command(image_path, output_path, mask_path)
        self.last_command = command
        if self.dry_run:
            return TextCleanResult(image_path, None, mask_path, self.name, False, ["dry-run: PanelCleaner command was not executed"], [], {"command": command})
        if not executable.exists():
            return TextCleanResult(image_path, None, None, self.name, False, [], ["PanelCleaner executable is not configured"], {"command": command})
        result = run_external_tool(command, dry_run=False, timeout_seconds=int(self.config.get("timeout_seconds", 300)))
        if result.errors:
            return TextCleanResult(image_path, None, mask_path, self.name, False, [], result.errors, {"command": command})
        return TextCleanResult(image_path, output_path, mask_path if mask_path and mask_path.exists() else None, self.name, True, [], [], {"command": command})
