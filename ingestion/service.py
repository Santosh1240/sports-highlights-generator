from __future__ import annotations

import os
import subprocess
from pathlib import Path

from utils.config import settings
from utils.logger import build_logger
from utils.models import AudioChunk, VideoFrame
from utils.queue_bus import EventBus


class IngestionService:
    def __init__(self, event_bus: EventBus) -> None:
        self.event_bus = event_bus
        self.logger = build_logger("ingestion")

    def run(self, input_video: str) -> None:
        self.logger.info("Starting ingestion for video: %s", input_video)
        os.makedirs(settings.temp_dir, exist_ok=True)
        frames_dir = Path(settings.temp_dir) / "frames"
        audio_dir = Path(settings.temp_dir) / "audio"
        frames_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)

        self._extract_frames(input_video, str(frames_dir))
        self._extract_audio_chunks(input_video, str(audio_dir))
        self.logger.info("Ingestion finished")

    def _extract_frames(self, input_video: str, output_dir: str) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_video,
            "-vf",
            f"fps={settings.frame_interval_seconds**-1:.3f}",
            f"{output_dir}/frame_%06d.jpg",
        ]
        self._run_ffmpeg(cmd, "frame extraction")

        frame_files = sorted(Path(output_dir).glob("frame_*.jpg"))
        for idx, frame in enumerate(frame_files):
            timestamp = idx * settings.frame_interval_seconds
            payload = VideoFrame(frame_path=str(frame), timestamp=timestamp)
            self.event_bus.video_frames.put(payload)
            self.logger.info("Pushed frame ts=%.2f path=%s", timestamp, frame)

    def _extract_audio_chunks(self, input_video: str, output_dir: str) -> None:
        chunk_pattern = f"{output_dir}/chunk_%06d.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_video,
            "-f",
            "segment",
            "-segment_time",
            str(settings.audio_chunk_seconds),
            "-ac",
            "1",
            "-ar",
            "16000",
            chunk_pattern,
        ]
        self._run_ffmpeg(cmd, "audio chunk extraction")

        chunk_files = sorted(Path(output_dir).glob("chunk_*.wav"))
        for idx, chunk in enumerate(chunk_files):
            timestamp = idx * settings.audio_chunk_seconds
            payload = AudioChunk(
                chunk_path=str(chunk),
                timestamp=timestamp,
                duration=settings.audio_chunk_seconds,
            )
            self.event_bus.audio_chunks.put(payload)
            self.logger.info("Pushed audio ts=%.2f path=%s", timestamp, chunk)

    def _run_ffmpeg(self, cmd: list[str], step_name: str) -> None:
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except FileNotFoundError:
            self.logger.error("FFmpeg not found. Install ffmpeg to enable %s.", step_name)
        except subprocess.CalledProcessError as exc:
            self.logger.error("FFmpeg failed during %s: %s", step_name, exc.stderr.decode("utf-8", "ignore"))
