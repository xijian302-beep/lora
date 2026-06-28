from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExternalToolResult:
    command: list[str]
    dry_run: bool
    return_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    output_json: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def run_external_tool(
    command: list[str],
    dry_run: bool = True,
    timeout_seconds: int = 300,
    cwd: Path | None = None,
    json_output_path: Path | None = None,
) -> ExternalToolResult:
    if dry_run:
        return ExternalToolResult(command=command, dry_run=True)
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except Exception as exc:
        return ExternalToolResult(command=command, dry_run=False, errors=[str(exc)])

    output_json = None
    errors: list[str] = []
    if json_output_path is not None and json_output_path.exists():
        try:
            value = json.loads(json_output_path.read_text(encoding="utf-8"))
            output_json = value if isinstance(value, dict) else None
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON output: {exc}")
    if completed.returncode != 0:
        errors.append(f"command failed with code {completed.returncode}")
    return ExternalToolResult(
        command=command,
        dry_run=False,
        return_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        output_json=output_json,
        errors=errors,
    )
