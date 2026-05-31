from queue import Queue

from utils.config import settings


class EventBus:
    def __init__(self) -> None:
        self.video_frames = Queue(maxsize=settings.queue_maxsize)
        self.audio_chunks = Queue(maxsize=settings.queue_maxsize)
        self.scoreboard_events = Queue(maxsize=settings.queue_maxsize)
        self.audio_commentary_events = Queue(maxsize=settings.queue_maxsize)
        self.audio_spikes = Queue(maxsize=settings.queue_maxsize)
        self.external_commentary_events = Queue(maxsize=settings.queue_maxsize)
        self.unified_events = Queue(maxsize=settings.queue_maxsize)
