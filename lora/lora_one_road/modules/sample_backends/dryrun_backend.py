from __future__ import annotations

from pathlib import Path
from typing import Any

from lora_one_road.modules.sample_backends.base import SamplingItem, SamplingReport


class DryRunSampleBackend:
    name = "dry-run"

    def generate(self, sample_config: dict[str, Any], output_dir: Path) -> SamplingReport:
        output_dir.mkdir(parents=True, exist_ok=True)
        lora_files = sample_config.get("lora_files") or [{"name": "NO_LORA_CHECKPOINT_DRY_RUN"}]
        prompts = sample_config.get("prompts") or []
        items: list[SamplingItem] = []
        for prompt in prompts:
            lora = lora_files[0] if isinstance(lora_files[0], dict) else {}
            items.append(
                SamplingItem(
                    prompt_name=str(prompt.get("name") or "sample"),
                    positive=str(prompt.get("positive") or ""),
                    negative=str(prompt.get("negative") or ""),
                    lora=str(lora.get("name") or "NO_LORA_CHECKPOINT_DRY_RUN"),
                    status="planned",
                    output_path=None,
                    warning="dry-run only; no image generated",
                )
            )
        return SamplingReport(
            backend=self.name,
            status="ok",
            real_images_generated=False,
            sample_count_planned=len(items),
            sample_count_generated=0,
            warnings=["Dry-run backend selected; no images were generated."],
            items=items,
            output_dir=str(output_dir),
        )
