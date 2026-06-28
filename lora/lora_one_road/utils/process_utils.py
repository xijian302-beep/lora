from __future__ import annotations

import subprocess


def format_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command)

