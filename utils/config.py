import os
from dataclasses import dataclass


@dataclass
class Settings:
    db_path: str = os.getenv("DB_PATH", "data/highlights.db")
    storage_dir: str = os.getenv("STORAGE_DIR", "data/storage")
    temp_dir: str = os.getenv("TEMP_DIR", "data/tmp")
    output_dir: str = os.getenv("OUTPUT_DIR", "data/output")
    queue_maxsize: int = int(os.getenv("QUEUE_MAXSIZE", "1024"))

    # Scoreboard crop defaults; should be tuned per feed.
    # Primary scoreboard crop: bottom-left run-wicket cluster (e.g. "128-3" / "128/3").
    scoreboard_x: int = int(os.getenv("SCOREBOARD_X", "0"))
    scoreboard_y: int = int(os.getenv("SCOREBOARD_Y", "300"))
    scoreboard_w: int = int(os.getenv("SCOREBOARD_W", "180"))
    scoreboard_h: int = int(os.getenv("SCOREBOARD_H", "60"))

    # Scoreboard auto-detection: scan bottom strip to find scoreboard region.
    scoreboard_auto_detect: bool = os.getenv("SCOREBOARD_AUTO_DETECT", "true").lower() in ("true", "1", "yes")
    # Number of frames to hold a locked-on scoreboard region before re-scanning.
    scoreboard_lock_frames: int = int(os.getenv("SCOREBOARD_LOCK_FRAMES", "100"))
    # Whether to use GPU for EasyOCR (set False on CPU-only machines).
    scoreboard_use_gpu: bool = os.getenv("SCOREBOARD_USE_GPU", "false").lower() in ("true", "1", "yes")

    audio_chunk_seconds: float = float(os.getenv("AUDIO_CHUNK_SECONDS", "3.0"))
    frame_interval_seconds: float = float(os.getenv("FRAME_INTERVAL_SECONDS", "1.0"))
    highlight_pre_seconds: float = float(os.getenv("HIGHLIGHT_PRE_SECONDS", "10.0"))
    highlight_post_seconds: float = float(os.getenv("HIGHLIGHT_POST_SECONDS", "10.0"))

    # LLM commentary classifier settings.
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "gemini-2.0-flash")
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "1.5"))


settings = Settings()
