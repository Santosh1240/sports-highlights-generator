from __future__ import annotations

import os
import json
import subprocess
from pathlib import Path

from highlight.caption import build_caption
from utils.config import settings
from utils.logger import build_logger
from utils.models import DetectedEvent, HighlightClip


class HighlightGenerator:
    def __init__(self) -> None:
        self.logger = build_logger("highlight")
        os.makedirs(settings.output_dir, exist_ok=True)

    def generate_clip(self, source_video: str, event_id: int, event: DetectedEvent) -> HighlightClip:
        start = max(0.0, event.timestamp - settings.highlight_pre_seconds)
        end = event.timestamp + settings.highlight_post_seconds

        out_path = Path(settings.output_dir) / f"highlight_{event_id}.mp4"
        self.logger.info(
            "Clip window event=%s ts=%.2f start=%.2f end=%.2f",
            event.event_type.value,
            event.timestamp,
            start,
            end,
        )
        self._cut(source_video, str(out_path), start, end)
        caption = build_caption(event.event_type)
        decision_basis = json.dumps(event.meta.get("decision", {}))
        return HighlightClip(
            event_id=event_id,
            event_type=event.event_type,
            timestamp=event.timestamp,
            clip_path=str(out_path),
            caption=caption,
            confidence=event.confidence,
            decision_basis=decision_basis,
        )

    def _cut(self, src: str, dst: str, start: float, end: float) -> None:
        duration = max(1.0, end - start)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            src,
            "-ss",
            str(start),
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            dst,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self.logger.info("Created highlight clip: %s", dst)
        except Exception as exc:
            self.logger.error("Failed clip generation: %s", exc)
