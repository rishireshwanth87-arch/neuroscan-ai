"""SQLite metadata-only scan history store (never stores raw uploaded images)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .config import HISTORY_DB_PATH


class HistoryStore:
    """Lightweight SQLite store for anonymized prediction metadata."""

    def __init__(self, db_path: Path = HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    file_sha256_prefix TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_uncertain INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    model_arch TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        file_sha256_prefix: str,
        predicted_class: str,
        confidence: float,
        is_uncertain: bool,
        latency_ms: float,
        model_arch: str,
    ) -> int:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_history (
                    created_at, file_sha256_prefix, predicted_class,
                    confidence, is_uncertain, latency_ms, model_arch
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    file_sha256_prefix[:12],
                    predicted_class,
                    float(confidence),
                    int(is_uncertain),
                    float(latency_ms),
                    model_arch,
                ),
            )
            conn.commit()
            if cur.lastrowid is None:
                raise RuntimeError("Failed to retrieve inserted scan_history row ID.")
            return int(cur.lastrowid)

    def list_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, file_sha256_prefix, predicted_class,
                       confidence, is_uncertain, latency_ms, model_arch
                FROM scan_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "file_sha256_prefix": r["file_sha256_prefix"],
                "predicted_class": r["predicted_class"],
                "confidence": round(float(r["confidence"]), 4),
                "is_uncertain": bool(r["is_uncertain"]),
                "latency_ms": round(float(r["latency_ms"]), 2),
                "model_arch": r["model_arch"],
            }
            for r in rows
        ]

    def delete_record(self, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scan_history WHERE id = ?", (record_id,))
            conn.commit()
            return cur.rowcount > 0
