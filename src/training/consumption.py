"""ConsumptionTracker — per-(provider, month) GPU/CPU hour tracking.

Stored in a small SQLite file so multiple processes can update without
racing. The router checks remaining budget before dispatching to a
provider with a monthly cap (Lightning: 22 GPU-hrs/month, Kaggle:
~130 GPU-hrs/month via 30/week, etc).

Schema:
    CREATE TABLE consumption (
        provider    TEXT NOT NULL,
        year_month  TEXT NOT NULL,  -- "YYYY-MM"
        job_name    TEXT NOT NULL,
        elapsed_s   REAL NOT NULL,
        recorded_at REAL NOT NULL,  -- epoch seconds
        cache_key   TEXT             -- optional, for audit
    );
    CREATE INDEX idx_provider_month ON consumption (provider, year_month);

All access serialized through threading.RLock — same pattern as the
scheduler JobStore fix (check_same_thread=False + lock) so FastAPI
handlers and background threads share one connection safely.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


_DEFAULT_DB = (
    Path(__file__).resolve().parent.parent.parent / "data"
    / "training_consumption.db"
)


def _current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


@dataclass
class ConsumptionRow:
    provider: str
    year_month: str
    job_name: str
    elapsed_s: float
    recorded_at: float
    cache_key: Optional[str] = None


class ConsumptionTracker:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consumption (
                    provider     TEXT NOT NULL,
                    year_month   TEXT NOT NULL,
                    job_name     TEXT NOT NULL,
                    elapsed_s    REAL NOT NULL,
                    recorded_at  REAL NOT NULL,
                    cache_key    TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_provider_month "
                "ON consumption (provider, year_month)"
            )

    def record(self,
                provider: str,
                job_name: str,
                elapsed_s: float,
                cache_key: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO consumption "
                "(provider, year_month, job_name, elapsed_s, recorded_at, cache_key) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    provider, _current_month(), job_name,
                    float(elapsed_s), time.time(), cache_key,
                ),
            )

    def monthly_used_hours(self, provider: str,
                             year_month: Optional[str] = None) -> float:
        ym = year_month or _current_month()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(elapsed_s), 0) AS total "
                "FROM consumption WHERE provider = ? AND year_month = ?",
                (provider, ym),
            ).fetchone()
        return float(row["total"] or 0) / 3600.0

    def summary(self, year_month: Optional[str] = None) -> Dict[str, float]:
        ym = year_month or _current_month()
        with self._lock:
            rows = self._conn.execute(
                "SELECT provider, COALESCE(SUM(elapsed_s), 0) AS total "
                "FROM consumption WHERE year_month = ? "
                "GROUP BY provider",
                (ym,),
            ).fetchall()
        return {r["provider"]: float(r["total"] or 0) / 3600.0 for r in rows}

    def recent(self, limit: int = 20) -> List[ConsumptionRow]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM consumption "
                "ORDER BY recorded_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            ConsumptionRow(
                provider=r["provider"],
                year_month=r["year_month"],
                job_name=r["job_name"],
                elapsed_s=float(r["elapsed_s"]),
                recorded_at=float(r["recorded_at"]),
                cache_key=r["cache_key"],
            )
            for r in rows
        ]
