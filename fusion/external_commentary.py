from __future__ import annotations

from typing import Iterable

from audio_commentary.llm_classifier import LLMCommentaryClassifier
from utils.config import settings
from utils.logger import build_logger
from utils.models import DetectedEvent, EventType
from utils.queue_bus import EventBus

logger = build_logger("external_commentary")

# Event type mapping from classifier result string to EventType enum.
_EVENT_TYPE_MAP = {
    "SIX": EventType.SIX,
    "FOUR": EventType.FOUR,
    "WICKET": EventType.WICKET,
}


def parse_external_commentary(lines: Iterable[tuple[float, str]], event_bus: EventBus) -> None:
    """Parse external commentary lines using LLM classifier with keyword fallback.

    Each line is a (timestamp, raw_text) tuple from an external commentary feed.
    """
    classifier = LLMCommentaryClassifier(
        api_key=settings.llm_api_key,
        model_name=settings.llm_model_name,
        timeout_seconds=settings.llm_timeout_seconds,
    )

    for ts, raw in lines:
        result = classifier.classify(raw)

        if result.event == "NONE":
            continue

        event_type = _EVENT_TYPE_MAP.get(result.event)
        if event_type is None:
            continue

        logger.info(
            "External commentary event=%s conf=%.2f source=%s text=%s",
            result.event,
            result.confidence,
            result.source,
            raw[:100],
        )

        event_bus.external_commentary_events.put(
            DetectedEvent(
                event_type=event_type,
                confidence=result.confidence,
                timestamp=ts,
                source="external_commentary",
                meta={"text": raw, "classifier_source": result.source},
            )
        )
