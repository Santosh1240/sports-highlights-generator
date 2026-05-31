from __future__ import annotations

import re
from typing import Any

from audio_commentary.llm_classifier import LLMCommentaryClassifier
from utils.config import settings
from utils.logger import build_logger
from utils.models import AudioChunk, DetectedEvent, EventType
from utils.queue_bus import EventBus

try:
    import whisper
except Exception:  # pragma: no cover
    whisper = None


NEGATION_PATTERNS = [
    r"almost a six",
    r"nearly a six",
    r"not out",
    r"no four",
    r"not a four",
    r"not a six",
    r"could have been four",
    r"would have been four",
    r"would have been six",
]

REPLAY_PATTERNS = [
    r"\breplay\b",
    r"\bre showing\b",
    r"\bone more look\b",
    r"\blet s look again\b",
]


class AudioCommentaryProcessingService:
    def __init__(self, event_bus: EventBus, whisper_model: str = "base") -> None:
        self.event_bus = event_bus
        self.logger = build_logger("audio_commentary")
        self.model = whisper.load_model(whisper_model) if whisper else None
        # Initialize the LLM classifier (Gemini Flash + enhanced keyword fallback).
        self.classifier = LLMCommentaryClassifier(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model_name,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    def run(self) -> None:
        while not self.event_bus.audio_chunks.empty():
            chunk: AudioChunk = self.event_bus.audio_chunks.get()
            result = self._transcribe(chunk.chunk_path)
            text = result.get("text", "")
            normalized = self._normalize(text)
            event_ts = self._estimate_event_timestamp(result, chunk.timestamp)
            event = self._detect_event(normalized, event_ts)
            if event:
                self.event_bus.audio_commentary_events.put(event)
                self.logger.info("Detected commentary event: %s text=%s", event, normalized)

    def _transcribe(self, audio_path: str) -> dict[str, Any]:
        if not self.model:
            self.logger.warning("Whisper unavailable; returning empty transcript")
            return {"text": "", "segments": []}
        try:
            out = self.model.transcribe(audio_path, language="en")
            return {"text": out.get("text", ""), "segments": out.get("segments", [])}
        except Exception as exc:  # pragma: no cover
            self.logger.warning("Whisper transcription failed: %s", exc)
            return {"text": "", "segments": []}

    def _estimate_event_timestamp(self, result: dict[str, Any], chunk_ts: float) -> float:
        segments = result.get("segments") or []
        if not segments:
            return chunk_ts + 1.5
        # Use first likely keyword-bearing segment to reduce trim offset drift.
        for seg in segments:
            seg_text = self._normalize(str(seg.get("text", "")))
            if re.search(r"\b(six|four|boundary|out|bowled|caught|wicket|gone|maximum)\b", seg_text):
                return chunk_ts + float(seg.get("start", 0.0))
        return chunk_ts + float(segments[0].get("start", 0.0))

    def _normalize(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _detect_event(self, text: str, timestamp: float) -> DetectedEvent | None:
        if not text:
            return None

        # Pre-filter: negation and replay checks are cheap — skip LLM call.
        for pat in NEGATION_PATTERNS:
            if re.search(pat, text):
                self.logger.info("Negation pattern matched, skipping: %s", text[:80])
                return None
        for pat in REPLAY_PATTERNS:
            if re.search(pat, text):
                self.logger.info("Replay pattern matched, skipping: %s", text[:80])
                return None

        # Classify using LLM (Gemini Flash) with keyword fallback.
        result = self.classifier.classify(text)

        if result.event == "NONE":
            return None

        event_type_map = {
            "SIX": EventType.SIX,
            "FOUR": EventType.FOUR,
            "WICKET": EventType.WICKET,
        }
        event_type = event_type_map.get(result.event)
        if event_type is None:
            return None

        self.logger.info(
            "Classification: event=%s conf=%.2f source=%s text=%s",
            result.event,
            result.confidence,
            result.source,
            text[:100],
        )

        return DetectedEvent(
            event_type=event_type,
            confidence=result.confidence,
            timestamp=timestamp,
            source="audio_commentary",
            meta={"text": text, "classifier_source": result.source},
        )
