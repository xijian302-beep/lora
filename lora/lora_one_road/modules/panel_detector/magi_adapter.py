from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from lora_one_road.modules.panel_detector.base import PanelBox, PanelDetectionResult
from lora_one_road.utils.external_tool import run_external_tool


class MagiAdapter:
    name = "magi"

    def __init__(self, config: dict[str, Any] | None = None, dry_run: bool = True, output_dir: Path | None = None) -> None:
        self.config = config or {}
        self.dry_run = dry_run
        self.output_dir = output_dir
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
    def _to_wsl_data_path(path: Path) -> str:
        text = str(path.resolve())
        if len(text) >= 3 and text[1:3] in {":\\", ":/"}:
            drive = text[0].lower()
            tail = text[3:].replace("\\", "/")
            return f"/mnt/{drive}/{tail}"
        return text.replace("\\", "/")

    @staticmethod
    def _wsl_to_unc(distro: str, path: str) -> Path:
        clean_path = path.strip().replace("\\", "/").lstrip("/")
        unc = f"\\\\wsl.localhost\\{distro}\\" + clean_path.replace("/", "\\")
        return Path(unc)

    @staticmethod
    def _data_arg(path: Path | str) -> str:
        if isinstance(path, str):
            return path if path.startswith("/") else path.replace("\\", "/")
        return MagiAdapter._to_wsl_data_path(path)

    def _is_wsl(self) -> bool:
        runner = str(self.config.get("runner") or "").lower()
        python = str(self.config.get("python") or "")
        script = str(self.config.get("script") or "")
        return runner == "wsl" or python.startswith("/") or script.startswith("/") or python.startswith("\\\\wsl") or script.startswith("\\\\wsl")

    def _wsl_distro(self) -> str:
        configured = str(self.config.get("distro") or "").strip()
        if configured:
            return configured
        for key in ("python", "script"):
            distro = self._wsl_distro_from_unc(str(self.config.get(key) or ""))
            if distro:
                return distro
        return "Ubuntu-24.04"

    def _tool_paths_exist(self) -> bool:
        python_text = str(self.config.get("python") or "").strip()
        script_text = str(self.config.get("script") or "").strip()
        if not python_text or not script_text:
            return False
        if self._is_wsl():
            command = [
                "wsl.exe",
                "-d",
                self._wsl_distro(),
                "--",
                "sh",
                "-lc",
                f"test -x {json.dumps(self._to_wsl_tool_path(python_text))} && test -f {json.dumps(self._to_wsl_tool_path(script_text))}",
            ]
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            except Exception:
                return False
            return completed.returncode == 0
        return Path(python_text).exists() and Path(script_text).exists()

    def build_command(self, image_path: Path, output_path: Path) -> list[str]:
        if self._is_wsl():
            return self.build_batch_command(image_path.parent, output_path.parent)
        python = str(self.config.get("python") or "")
        script = str(self.config.get("script") or "")
        model_name = str(self.config.get("model_name") or "ragavsachdeva/magiv3")
        device = str(self.config.get("device") or "cuda")
        return [python, script, "--image", str(image_path), "--output", str(output_path), "--model-name", model_name, "--device", device]

    def build_batch_command(self, input_dir: Path | str, output_dir: Path | str) -> list[str]:
        python = str(self.config.get("python") or "")
        script = str(self.config.get("script") or "")
        model_id = str(self.config.get("model_id") or self.config.get("model_name") or "ragavsachdeva/magi")
        device = str(self.config.get("device") or "").strip()
        batch_size = str(self.config.get("batch_size") or self.config.get("batch-size") or 4)
        min_short_side = str(self.config.get("min_short_side") or self.config.get("min-short-side") or 256)
        if self._is_wsl():
            command = [
                "wsl.exe",
                "-d",
                self._wsl_distro(),
                "--",
                self._to_wsl_tool_path(python),
                self._to_wsl_tool_path(script),
                "--input-dir",
                self._data_arg(input_dir),
                "--output-dir",
                self._data_arg(output_dir),
                "--model-id",
                model_id,
                "--batch-size",
                batch_size,
                "--min-short-side",
                min_short_side,
            ]
        else:
            command = [
                python,
                script,
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--model-id",
                model_id,
                "--batch-size",
                batch_size,
                "--min-short-side",
                min_short_side,
            ]
        if device:
            command.extend(["--device", device])
        if self.config.get("recursive"):
            command.append("--recursive")
        if self.config.get("fallback_fullpage"):
            command.append("--fallback-fullpage")
        if self.config.get("local_files_only"):
            command.append("--local-files-only")
        return command

    @staticmethod
    def _panels_from_meta(meta_path: Path) -> tuple[list[PanelBox], list[str]]:
        warnings: list[str] = []
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        panels: list[PanelBox] = []
        for panel in payload.get("panels", []):
            bbox = panel.get("bbox", [0, 0, 0, 0])
            if len(bbox) < 4:
                warnings.append("panel bbox is missing or invalid")
                continue
            x1, y1, x2, y2 = [int(round(float(value))) for value in bbox[:4]]
            if x2 <= x1 or y2 <= y1:
                warnings.append("panel bbox has non-positive size")
                continue
            panels.append(
                PanelBox(
                    x=x1,
                    y=y1,
                    width=x2 - x1,
                    height=y2 - y1,
                    confidence=panel.get("confidence"),
                    source="magi",
                    metadata={"external": True, "magi_file": panel.get("file")},
                )
            )
        if not panels:
            warnings.append("Magi returned 0 panels")
        return panels, warnings

    def _stage_for_wsl(self, image_paths: list[Path], report_output_dir: Path) -> tuple[str, str, Path]:
        distro = self._wsl_distro()
        staging_root = str(self.config.get("staging_dir") or "/home/administrator/.cache/lora_one_road/magi_runs")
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
        report_output_dir.mkdir(parents=True, exist_ok=True)
        return wsl_input_dir, wsl_output_dir, unc_output_dir

    def detect_batch(self, image_paths: list[Path]) -> list[PanelDetectionResult]:
        if not image_paths:
            return []
        warnings: list[str] = []
        errors: list[str] = []
        input_dir = image_paths[0].parent
        output_dir = self.output_dir or input_dir / "_magi_panels"
        output_dir.mkdir(parents=True, exist_ok=True)
        parse_output_dir = output_dir
        if self._is_wsl() and self.config.get("use_staging", True):
            command_input_dir, command_output_dir, staged_output_dir = self._stage_for_wsl(image_paths, output_dir)
            parse_output_dir = staged_output_dir
            command = self.build_batch_command(command_input_dir, command_output_dir)
        else:
            command = self.build_batch_command(input_dir, output_dir)
        self.last_command = command

        if self.dry_run:
            return [
                PanelDetectionResult(path, [], self.name, ["dry-run: Magi command was not executed"], [], raw_output_path=output_dir)
                for path in image_paths
            ]
        if not self._tool_paths_exist():
            return [
                PanelDetectionResult(
                    path,
                    [],
                    self.name,
                    [],
                    ["Magi is not configured or python/script path does not exist"],
                    raw_output_path=output_dir,
                )
                for path in image_paths
            ]

        result = run_external_tool(
            command,
            dry_run=False,
            timeout_seconds=int(self.config.get("timeout_seconds", 1800)),
        )
        errors.extend(result.errors)
        if errors:
            return [PanelDetectionResult(path, [], self.name, warnings, errors, raw_output_path=output_dir) for path in image_paths]

        results: list[PanelDetectionResult] = []
        if parse_output_dir != output_dir and parse_output_dir.exists():
            shutil.copytree(parse_output_dir, output_dir, dirs_exist_ok=True)

        meta_dir = parse_output_dir / "_magi_meta"
        for image_path in image_paths:
            meta_path = meta_dir / f"{image_path.stem}.json"
            if not meta_path.exists():
                results.append(PanelDetectionResult(image_path, [], self.name, warnings, [f"Magi meta file not found: {meta_path}"], raw_output_path=meta_path))
                continue
            try:
                panels, panel_warnings = self._panels_from_meta(meta_path)
            except Exception as exc:
                results.append(PanelDetectionResult(image_path, [], self.name, warnings, [f"failed to parse Magi meta: {exc}"], raw_output_path=meta_path))
                continue
            results.append(PanelDetectionResult(image_path, panels, self.name, warnings + panel_warnings, [], raw_output_path=meta_path))
        return results

    def detect(self, image_path: Path) -> PanelDetectionResult:
        warnings: list[str] = []
        errors: list[str] = []
        output_dir = self.output_dir or image_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{image_path.stem}_magi_panels.json"

        command = self.build_command(image_path, output_path)
        self.last_command = command
        if self.dry_run:
            warnings.append("dry-run: Magi command was not executed")
            return PanelDetectionResult(image_path, [], self.name, warnings, errors, raw_output_path=output_path)

        if self._is_wsl():
            return self.detect_batch([image_path])[0]

        if not self._tool_paths_exist():
            errors.append("Magi is not configured or python/script path does not exist")
            return PanelDetectionResult(image_path, [], self.name, warnings, errors, raw_output_path=output_path)

        result = run_external_tool(
            command,
            dry_run=False,
            timeout_seconds=int(self.config.get("timeout_seconds", 300)),
            json_output_path=output_path,
        )
        errors.extend(result.errors)
        if errors:
            return PanelDetectionResult(image_path, [], self.name, warnings, errors, raw_output_path=output_path)

        payload = result.output_json or json.loads(output_path.read_text(encoding="utf-8"))
        panels: list[PanelBox] = []
        for panel in payload.get("panels", []):
            bbox = panel.get("bbox", [0, 0, 0, 0])
            panels.append(
                PanelBox(
                    x=int(bbox[0]),
                    y=int(bbox[1]),
                    width=int(bbox[2]),
                    height=int(bbox[3]),
                    confidence=panel.get("confidence"),
                    source="magi",
                    metadata={"external": True},
                )
            )
        return PanelDetectionResult(image_path, panels, self.name, warnings, errors, raw_output_path=output_path)
