from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from lora_one_road.modules.validator import validate_project  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a LoraOneRoad project before the next stage.")
    parser.add_argument("--project", required=True, type=Path, help="Path to a LoraOneRoad project directory.")
    args = parser.parse_args()

    result = validate_project(args.project)
    for line in result.format_lines():
        print(line)
    print(f"Summary: PASS/WARN/FAIL = {len(result.items) - result.warn_count - result.fail_count}/{result.warn_count}/{result.fail_count}")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
