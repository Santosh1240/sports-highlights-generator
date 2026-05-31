from __future__ import annotations

from collections import defaultdict

from utils.logger import build_logger
from utils.models import AudioSpike, DetectedEvent
from utils.queue_bus import EventBus


class EventFusionEngine:
    def __init__(self, event_bus: EventBus, emit_threshold: float = 0.8, align_window: float = 3.0) -> None:
        self.event_bus = event_bus
        self.logger = build_logger("fusion")
        self.emit_threshold = emit_threshold
        self.align_window = align_window
        self.dedupe_window = 8.0
        self.replay_cooldown = 30.0

    def run(self) -> None:
        scoreboard = self._drain_events(self.event_bus.scoreboard_events)
        commentary = self._drain_events(self.event_bus.audio_commentary_events)
        external = self._drain_events(self.event_bus.external_commentary_events)
        all_events = scoreboard + commentary + external
        spikes = self._drain_spikes()

        grouped = defaultdict(list)
        for ev in all_events:
            bucket = round(ev.timestamp / self.align_window)
            grouped[bucket].append(ev)

        emitted: list[DetectedEvent] = []
        for bucket in sorted(grouped):
            events = grouped[bucket]
            fused = self._fuse_group(events, all_events, spikes)
            if fused and fused.confidence >= self.emit_threshold:
                if self._is_duplicate(fused, emitted):
                    continue
                if self._is_replay_like(fused, emitted):
                    self.logger.info("Dropped replay-like event: %s", fused)
                    continue
                self.event_bus.unified_events.put(fused)
                emitted.append(fused)
                self.logger.info("Emitted unified event: %s", fused)

    def _drain_events(self, q) -> list[DetectedEvent]:
        out: list[DetectedEvent] = []
        while not q.empty():
            out.append(q.get())
        return out

    def _drain_spikes(self) -> list[AudioSpike]:
        out: list[AudioSpike] = []
        while not self.event_bus.audio_spikes.empty():
            out.append(self.event_bus.audio_spikes.get())
        return out

    def _has_spike_near(self, ts: float, spikes: list[AudioSpike]) -> bool:
        for sp in spikes:
            if sp.spike and abs(sp.timestamp - ts) <= self.align_window:
                return True
        return False

    def _nearby_same_type_count(self, candidate: DetectedEvent, all_events: list[DetectedEvent], window: float = 6.0) -> int:
        count = 0
        for ev in all_events:
            if ev.event_type == candidate.event_type and abs(ev.timestamp - candidate.timestamp) <= window:
                count += 1
        return count

    def _is_duplicate(self, event: DetectedEvent, emitted: list[DetectedEvent]) -> bool:
        for existing in emitted:
            if existing.event_type == event.event_type and abs(existing.timestamp - event.timestamp) <= self.dedupe_window:
                return True
        return False

    def _is_replay_like(self, event: DetectedEvent, emitted: list[DetectedEvent]) -> bool:
        if event.source == "scoreboard":
            return False
        for existing in emitted:
            # If same event repeats too soon, it is likely replay/package cut.
            if existing.source == "scoreboard":
                continue
            if existing.event_type == event.event_type and 0 < (event.timestamp - existing.timestamp) <= self.replay_cooldown:
                return True
        return False

    def _fuse_group(
        self,
        events: list[DetectedEvent],
        all_events: list[DetectedEvent],
        spikes: list[AudioSpike],
    ) -> DetectedEvent | None:
        scoreboard_events = [e for e in events if e.source == "scoreboard"]
        if scoreboard_events:
            chosen = scoreboard_events[0]
            chosen.confidence = 0.95
            chosen.meta["decision"] = {
                "rule": "scoreboard_override",
                "sources": ["scoreboard"],
                "spike_support": self._has_spike_near(chosen.timestamp, spikes),
            }
            return chosen

        if not events:
            return None
        best = max(events, key=lambda e: e.confidence)
        agreeing = [e for e in events if e.event_type == best.event_type]
        confidence = best.confidence

        if len(agreeing) >= 2:
            confidence += 0.12
        # Promote repeated commentary/external mentions close in time (e.g. boundary call echoed twice).
        nearby_support = self._nearby_same_type_count(best, all_events)
        if nearby_support >= 2:
            confidence += 0.15
        spike_support = self._has_spike_near(best.timestamp, spikes)
        if spike_support:
            confidence += 0.1

        best.confidence = min(confidence, 0.98)
        best.meta["decision"] = {
            "rule": "multimodal_fusion",
            "sources": sorted(list({e.source for e in agreeing})),
            "agreeing_signals": len(agreeing),
            "nearby_same_type": nearby_support,
            "spike_support": spike_support,
        }
        return best
