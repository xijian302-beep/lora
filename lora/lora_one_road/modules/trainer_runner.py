from __future__ import annotations

import json
import logging
import subprocess
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from lora_one_road.project import ProjectState

logger = logging.getLogger(__name__)

TrainStatus = Literal["dry_run", "succeeded", "failed", "interrupted"]
OutputCallback = Callable[[str], None]


@dataclass(frozen=True)
class TrainResult:
    status: TrainStatus
    command: str
    return_code: int | None
    log_path: Path
    error_report_path: Path | None = None

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["log_path"] = str(self.log_path)
        data["error_report_path"] = str(self.error_report_path) if self.error_report_path else None
        return data


def load_train_command(project: ProjectState) -> str:
    """Load the latest training command from project state or train_command.txt."""
    command_path = project.project_dir / "train_config" / "train_command.txt"
    if command_path.exists():
        command = command_path.read_text(encoding="utf-8-sig").strip()
    else:
        command = project.last_train_command.strip()

    if not command:
        raise FileNotFoundError(
            f"No training command found. Generate one first with make-config: {command_path}"
        )
    return command


def _write_error_report(
    project: ProjectState,
    command: str,
    log_path: Path,
    error_type: str,
    message: str,
    return_code: int | None = None,
) -> Path:
    report_path = project.project_dir / "report" / "error_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stage": "train",
        "error_type": error_type,
        "message": message,
        "return_code": return_code,
        "command": command,
        "log_path": str(log_path.resolve()),
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def _stream_reader(
    stream_name: str,
    stream: object,
    log_file: object,
    lock: threading.Lock,
    output_callback: OutputCallback | None,
) -> None:
    for line in iter(stream.readline, ""):
        text = str(line)
        if not text:
            break
        prefixed = f"[{stream_name}] {text}"
        with lock:
            log_file.write(prefixed)
            log_file.flush()
        if output_callback is not None:
            try:
                output_callback(prefixed.rstrip("\r\n"))
            except Exception as exc:
                logger.warning("Output callback failed for %s stream: %s", stream_name, exc)
    stream.close()


def run_training(
    project: ProjectState,
    dry_run: bool = True,
    output_callback: OutputCallback | None = None,
) -> TrainResult:
    """Run or preview the generated external training command."""
    command = load_train_command(project)
    log_path = project.project_dir / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    project.last_train_command = command

    if dry_run:
        project.current_stage = "train_dry_run"
        project.save()
        if output_callback is not None:
            output_callback(command)
        logger.info("Training dry-run command=%s", command)
        return TrainResult(status="dry_run", command=command, return_code=None, log_path=log_path)

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n=== Train started {datetime.now(timezone.utc).isoformat()} ===\n")
        log_file.write(command + "\n")
        log_file.flush()

        process: subprocess.Popen[str] | None = None
        try:
            process = subprocess.Popen(
                command,
                cwd=str(project.project_dir),
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            lock = threading.Lock()
            threads = [
                threading.Thread(
                    target=_stream_reader,
                    args=("stdout", process.stdout, log_file, lock, output_callback),
                    daemon=True,
                ),
                threading.Thread(
                    target=_stream_reader,
                    args=("stderr", process.stderr, log_file, lock, output_callback),
                    daemon=True,
                ),
            ]
            for thread in threads:
                thread.start()

            return_code = process.wait()
            for thread in threads:
                thread.join(timeout=5)

            if return_code == 0:
                project.current_stage = "trained"
                project.save()
                log_file.write(f"=== Train succeeded {datetime.now(timezone.utc).isoformat()} ===\n")
                logger.info("Training succeeded command=%s", command)
                return TrainResult(status="succeeded", command=command, return_code=return_code, log_path=log_path)

            message = f"Training process exited with code {return_code}"
            error_report_path = _write_error_report(
                project,
                command=command,
                log_path=log_path,
                error_type="process_failed",
                message=message,
                return_code=return_code,
            )
            project.current_stage = "train_failed"
            project.save()
            log_file.write(f"=== Train failed {datetime.now(timezone.utc).isoformat()} code={return_code} ===\n")
            logger.error(message)
            return TrainResult(
                status="failed",
                command=command,
                return_code=return_code,
                log_path=log_path,
                error_report_path=error_report_path,
            )
        except KeyboardInterrupt:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            error_report_path = _write_error_report(
                project,
                command=command,
                log_path=log_path,
                error_type="interrupted",
                message="Training interrupted by user",
                return_code=process.returncode if process is not None else None,
            )
            project.current_stage = "train_interrupted"
            project.save()
            log_file.write(f"=== Train interrupted {datetime.now(timezone.utc).isoformat()} ===\n")
            logger.warning("Training interrupted command=%s", command)
            return TrainResult(
                status="interrupted",
                command=command,
                return_code=process.returncode if process is not None else None,
                log_path=log_path,
                error_report_path=error_report_path,
            )
        except Exception as exc:
            if process is not None and process.poll() is None:
                process.terminate()
            error_report_path = _write_error_report(
                project,
                command=command,
                log_path=log_path,
                error_type=exc.__class__.__name__,
                message=str(exc),
            )
            project.current_stage = "train_failed"
            project.save()
            log_file.write(f"=== Train error {datetime.now(timezone.utc).isoformat()} ===\n")
            logger.exception("Training failed before completion: %s", exc)
            return TrainResult(
                status="failed",
                command=command,
                return_code=None,
                log_path=log_path,
                error_report_path=error_report_path,
            )


def build_train_command(project: ProjectState | None = None) -> list[str]:
    if project is None:
        raise ValueError("project is required")
    return [load_train_command(project)]
