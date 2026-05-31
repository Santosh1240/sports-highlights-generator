from __future__ import annotations

import argparse

from audio_commentary.service import AudioCommentaryProcessingService
from audio_signal.service import AudioSignalDetectionService
from fusion.service import EventFusionEngine
from highlight.service import HighlightGenerator
from ingestion.service import IngestionService
from scoreboard.service import ScoreboardDetectionService
from storage.repository import StorageRepository
from utils.logger import build_logger
from utils.queue_bus import EventBus


logger = build_logger("main")


def run_pipeline(
    input_video: str,
    debug_scoreboard: bool = False,
    scoreboard_debug_every: int = 30,
) -> None:
    bus = EventBus()
    repo = StorageRepository()
    ingestor = IngestionService(bus)
    scoreboard = ScoreboardDetectionService(
        bus,
        debug_scoreboard=debug_scoreboard,
        debug_every_n_frames=scoreboard_debug_every,
    )
    commentary = AudioCommentaryProcessingService(bus)
    signal = AudioSignalDetectionService(bus)
    fusion = EventFusionEngine(bus)
    highlighter = HighlightGenerator()

    ingestor.run(input_video)
    scoreboard.run()
    signal.run()
    commentary.run()

    fusion.run()

    event_id = 1
    while not bus.unified_events.empty():
        event = bus.unified_events.get()
        decision = event.meta.get("decision", {})
        logger.info(
            "Clip decision event=%s ts=%.2f conf=%.2f source=%s evidence=%s",
            event.event_type.value,
            event.timestamp,
            event.confidence,
            event.source,
            decision,
        )
        clip = highlighter.generate_clip(input_video, event_id, event)
        repo.save_highlight(clip)
        logger.info("Saved highlight: %s", clip)
        event_id += 1

    logger.info("Pipeline complete. Generated %d highlights", event_id - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time cricket highlight generator")
    parser.add_argument("--input", required=True, help="Path to match video")
    parser.add_argument(
        "--debug-scoreboard",
        action="store_true",
        help="Save periodic scoreboard crops and OCR text in data/debug/scoreboard",
    )
    parser.add_argument(
        "--scoreboard-debug-every",
        type=int,
        default=30,
        help="Save scoreboard debug artifacts every N frames",
    )
    args = parser.parse_args()
    run_pipeline(
        args.input,
        debug_scoreboard=args.debug_scoreboard,
        scoreboard_debug_every=args.scoreboard_debug_every,
    )
