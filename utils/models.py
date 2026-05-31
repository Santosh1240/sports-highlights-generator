from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    FOUR = "FOUR"
    SIX = "SIX"
    WICKET = "WICKET"


@dataclass
class VideoFrame:
    frame_path: str
    timestamp: float


@dataclass
class AudioChunk:
    chunk_path: str
    timestamp: float
    duration: float


@dataclass
class DetectedEvent:
    event_type: EventType
    confidence: float
    timestamp: float
    source: str
    meta: dict = field(default_factory=dict)


@dataclass
class AudioSpike:
    spike: bool
    intensity: float
    timestamp: float


@dataclass
class HighlightClip:
    event_id: Optional[int]
    event_type: EventType
    timestamp: float
    clip_path: str
    caption: str
    confidence: float
    decision_basis: str = ""
