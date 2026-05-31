from __future__ import annotations

import os
import sqlite3

from utils.config import settings
from utils.models import HighlightClip


class StorageRepository:
    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or settings.db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS highlights (
                    event_id INTEGER PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    video_path TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    decision_basis TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._ensure_column(conn, "highlights", "decision_basis", "TEXT NOT NULL DEFAULT ''")
            conn.commit()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {r["name"] for r in rows}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def save_highlight(self, clip: HighlightClip) -> int:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO highlights
                (event_id, event_type, timestamp, video_path, caption, confidence, decision_basis)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip.event_id,
                    clip.event_type.value,
                    clip.timestamp,
                    clip.clip_path,
                    clip.caption,
                    clip.confidence,
                    clip.decision_basis,
                ),
            )
            conn.commit()
        return clip.event_id or -1

    def list_highlights(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM highlights ORDER BY timestamp").fetchall()
        return [dict(r) for r in rows]

    def get_highlight(self, event_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM highlights WHERE event_id = ?", (event_id,)).fetchone()
        return dict(row) if row else None
