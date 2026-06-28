from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from uuid import uuid4

from lora_one_road.modules.captioner.base import BaseCaptioner, CaptionContext, CaptionMode
from lora_one_road.modules.captioner.sidecar_captioner import split_tags
from lora_one_road.utils.external_tool import run_external_tool


class WD14Adapter(BaseCaptioner):
    mode: CaptionMode = "wd14"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        dry_run: bool = True,
        fallback: BaseCaptioner | None = None,
    ) -> None:
        self.config = config or {}
        self.dry_run = dry_run
        self.fallback = fallback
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

    @staticmethod
    def _shell_quote(value: str) -> str:
        return "'" + value.replace("'", "'\"'\"'") + "'"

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
                f"test -x {self._shell_quote(self._to_wsl_tool_path(python_text))} && test -f {self._shell_quote(self._to_wsl_tool_path(script_text))}",
            ]
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
            except Exception:
                return False
            return completed.returncode == 0
        return Path(python_text).exists() and Path(script_text).exists()

    def build_command(self, image_path: Path, output_path: Path) -> list[str]:
        return [
            str(self.config.get("python") or ""),
            str(self.config.get("script") or ""),
            "--image",
            str(image_path),
            "--output",
            str(output_path),
            "--model",
            str(self.config.get("model") or "wd-v1-4-convnextv2-tagger-v2"),
            "--threshold",
            str(self.config.get("threshold", 0.35)),
        ]

    def build_batch_command(self, input_dir: str | Path, output_dir: str | Path, prefix: str) -> list[str]:
        python = str(self.config.get("python") or "")
        script = str(self.config.get("script") or "")
        repo_id = str(self.config.get("repo_id") or self.config.get("model") or "SmilingWolf/wd-v1-4-convnextv2-tagger-v2")
        general_threshold = str(self.config.get("general_threshold") or self.config.get("threshold") or 0.35)
        character_threshold = str(self.config.get("character_threshold") or 0.85)
        if self._is_wsl():
            command = [
                "wsl.exe",
                "-d",
                self._wsl_distro(),
                "--",
                self._to_wsl_tool_path(python),
                self._to_wsl_tool_path(script),
            ]
        else:
            command = [python, script]
        command.extend(
            [
                "--input-dir",
                str(input_dir).replace("\\", "/"),
                "--output-dir",
                str(output_dir).replace("\\", "/"),
                "--repo-id",
                repo_id,
                "--general-threshold",
                general_threshold,
                "--character-threshold",
                character_threshold,
                "--prefix",
                prefix,
            ]
        )
        if self.config.get("model_path"):
            command.extend(["--model-path", str(self.config["model_path"])])
        if self.config.get("tags_csv_path"):
            command.extend(["--tags-csv-path", str(self.config["tags_csv_path"])])
        if self.config.get("recursive"):
            command.append("--recursive")
        if self.config.get("include_character_tags"):
            command.append("--include-character-tags")
        return command

    def _stage_for_wsl(self, image_paths: list[Path]) -> tuple[str, str, Path]:
        distro = self._wsl_distro()
        staging_root = str(self.config.get("staging_dir") or "/home/administrator/.cache/lora_one_road/wd14_runs")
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

    def generate_batch(self, image_paths: list[Path], context: CaptionContext) -> dict[Path, tuple[list[str], list[str]]]:
        if not image_paths:
            return {}
        if self.dry_run:
            if self.fallback is None:
                return {path: ([], ["dry-run: WD14 command was not executed"]) for path in image_paths}
            return {path: (*self.fallback.generate_tags(path, context),) for path in image_paths}
        if not self._tool_paths_exist():
            if self.fallback is None:
                return {path: ([], ["WD14 not configured"]) for path in image_paths}
            return {path: (self.fallback.generate_tags(path, context)[0], ["WD14 not configured; fallback captioner used", *self.fallback.generate_tags(path, context)[1]]) for path in image_paths}

        output_dir = context.project.project_dir / "report" / "wd14_outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        parse_output_dir = output_dir
        if self._is_wsl() and self.config.get("use_staging", True):
            command_input_dir, command_output_dir, staged_output_dir = self._stage_for_wsl(image_paths)
            parse_output_dir = staged_output_dir
            command = self.build_batch_command(command_input_dir, command_output_dir, context.trigger_word)
        else:
            command = self.build_batch_command(image_paths[0].parent, output_dir, context.trigger_word)
        self.last_command = command
        result = run_external_tool(command, dry_run=False, timeout_seconds=int(self.config.get("timeout_seconds", 1800)))
        if result.errors:
            if self.fallback is None:
                return {path: ([], result.errors) for path in image_paths}
            rows: dict[Path, tuple[list[str], list[str]]] = {}
            for path in image_paths:
                tags, warnings = self.fallback.generate_tags(path, context)
                rows[path] = (tags, [*result.errors, "WD14 failed; fallback captioner used", *warnings])
            return rows
        if parse_output_dir != output_dir and parse_output_dir.exists():
            shutil.copytree(parse_output_dir, output_dir, dirs_exist_ok=True)
        rows: dict[Path, tuple[list[str], list[str]]] = {}
        for path in image_paths:
            caption_path = parse_output_dir / f"{path.stem}.txt"
            if not caption_path.exists():
                rows[path] = ([], [f"WD14 caption file not found: {caption_path}"])
                continue
            rows[path] = (split_tags(caption_path.read_text(encoding="utf-8")), [])
        return rows

    def generate_tags(self, image_path: Path, context: CaptionContext) -> tuple[list[str], list[str]]:
        if self._is_wsl():
            return self.generate_batch([image_path], context)[image_path]
        output_path = context.project.project_dir / "report" / "wd14_outputs" / f"{image_path.stem}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = self.build_command(image_path, output_path)
        self.last_command = command
        if self.dry_run:
            if self.fallback is not None:
                tags, warnings = self.fallback.generate_tags(image_path, context)
                return tags, ["dry-run: WD14 command was not executed", *warnings]
            return [], ["dry-run: WD14 command was not executed"]
        if not self._tool_paths_exist():
            if self.fallback is not None:
                tags, warnings = self.fallback.generate_tags(image_path, context)
                return tags, ["WD14 not configured; fallback captioner used", *warnings]
            return [], ["WD14 not configured"]
        result = run_external_tool(command, dry_run=False, timeout_seconds=int(self.config.get("timeout_seconds", 300)), json_output_path=output_path)
        if result.errors:
            if self.fallback is not None:
                tags, warnings = self.fallback.generate_tags(image_path, context)
                return tags, [*result.errors, "WD14 failed; fallback captioner used", *warnings]
            return [], result.errors
        if output_path.suffix.lower() == ".txt":
            return split_tags(output_path.read_text(encoding="utf-8")), []
        payload = result.output_json or json.loads(output_path.read_text(encoding="utf-8"))
        tags = payload.get("tags", [])
        return [str(tag) for tag in tags], []
