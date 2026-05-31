from __future__ import annotations

import numpy as np

from utils.logger import build_logger
from utils.models import AudioChunk, AudioSpike
from utils.queue_bus import EventBus

try:
    import librosa
except Exception:  # pragma: no cover
    librosa = None


class AudioSignalDetectionService:
    def __init__(self, event_bus: EventBus, spike_threshold: float = 0.2) -> None:
        self.event_bus = event_bus
        self.logger = build_logger("audio_signal")
        self.spike_threshold = spike_threshold

    def run(self) -> None:
        buffered_chunks: list[AudioChunk] = []
        while not self.event_bus.audio_chunks.empty():
            buffered_chunks.append(self.event_bus.audio_chunks.get())
        for chunk in buffered_chunks:
            spike = self._detect_spike(chunk)
            self.event_bus.audio_spikes.put(spike)
            self.logger.info("Detected spike=%s intensity=%.3f ts=%.2f", spike.spike, spike.intensity, spike.timestamp)
            # Re-publish chunk for downstream services consuming same stream.
            self.event_bus.audio_chunks.put(chunk)

    def _detect_spike(self, chunk: AudioChunk) -> AudioSpike:
        if librosa is None:
            return AudioSpike(spike=False, intensity=0.0, timestamp=chunk.timestamp)
        try:
            y, _ = librosa.load(chunk.chunk_path, sr=16000, mono=True)
            rms = librosa.feature.rms(y=y).flatten()
            intensity = float(np.percentile(rms, 95)) if len(rms) else 0.0
            return AudioSpike(
                spike=intensity >= self.spike_threshold,
                intensity=intensity,
                timestamp=chunk.timestamp,
            )
        except Exception as exc:  # pragma: no cover
            self.logger.warning("Spike detection failed: %s", exc)
            return AudioSpike(spike=False, intensity=0.0, timestamp=chunk.timestamp)
