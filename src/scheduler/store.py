"""SQLite-backed job store for the Loki scheduler.

One row per scheduled job. The store is the durable source of truth — the
engine, skill, and REST endpoints all read and write through here. All
writes happen inside transactions so a crashed tick leaves no half-state.

Job lifecycle:
  1. insert() creates the row with next_run_at computed by the caller
  2. due(now) returns rows with enabled=1 AND next_run_at <= now
  3. on fire: engine calls mark_fired() which atomically bumps
     next_run_at (for recurring) or disables (one-shot / max_runs hit)
  4. update()/delete() for manual management

The table is intentionally wide-but-flat (no joins) so the tick query
stays cheap.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path("data") / "scheduler.db"


# ─── Row dataclass ───────────────────────────────────────────────────────────


@dataclass
class Job:
    id: str
    owner: str                 # session_id, "system", or agent:name
    creator: str               # who scheduled it (loki, user, agent:name)
    name: str
    description: str
    trigger_type: str          # "cron" | "interval" | "once"
    trigger_spec: str          # canonical form (from Trigger.canonical())
    next_run_at: int           # unix ts; 0 = disabled
    last_run_at: int = 0
    run_count: int = 0
    max_runs: Optional[int] = None
    enabled: int = 1           # 0/1; sqlite has no bool
    action_type: str = "loki_prompt"     # "loki_prompt" | "skill" | "agent"
    action_payload: Dict[str, Any] = field(default_factory=dict)
    generation: int = 1        # 1 = user, 2 = scheduled-by-scheduler; 3+ blocked
    created_at: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ─── Store ───────────────────────────────────────────────────────────────────


class JobStore:
    """SQLite job store. Safe for single-process use; not multi-writer.

    The connection is opened with check_same_thread=False so it can
    be shared between FastAPI request handlers (which run on the
    event loop thread) and the scheduler engine's tick task (which
    asyncio may schedule onto a different executor thread). All
    access is serialized through self._lock so concurrent readers
    and writers can't race on the shared connection.
    """

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id              TEXT PRIMARY KEY,
                owner           TEXT NOT NULL,
                creator         TEXT NOT NULL,
                name            TEXT NOT NULL,
                description     TEXT NOT NULL DEFAULT '',
                trigger_type    TEXT NOT NULL,
                trigger_spec    TEXT NOT NULL,
                next_run_at     INTEGER NOT NULL,
                last_run_at     INTEGER NOT NULL DEFAULT 0,
                run_count       INTEGER NOT NULL DEFAULT 0,
                max_runs        INTEGER,
                enabled         INTEGER NOT NULL DEFAULT 1,
                action_type     TEXT NOT NULL,
                action_payload  TEXT NOT NULL DEFAULT '{}',
                generation      INTEGER NOT NULL DEFAULT 1,
                created_at      INTEGER NOT NULL,
                metadata        TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_due ON jobs (enabled, next_run_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_owner ON jobs (owner)"
        )

    # ─── CRUD ────────────────────────────────────────────────────────────

    def insert(self, job: Job) -> Job:
        if not job.id:
            job.id = uuid.uuid4().hex
        if not job.created_at:
            job.created_at = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, owner, creator, name, description, trigger_type, trigger_spec,
                    next_run_at, last_run_at, run_count, max_runs, enabled,
                    action_type, action_payload, generation, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id, job.owner, job.creator, job.name, job.description,
                    job.trigger_type, job.trigger_spec, job.next_run_at,
                    job.last_run_at, job.run_count, job.max_runs, job.enabled,
                    job.action_type, json.dumps(job.action_payload), job.generation,
                    job.created_at, json.dumps(job.metadata),
                ),
            )
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return _row_to_job(row) if row else None

    def list(
        self,
        owner: Optional[str] = None,
        enabled: Optional[bool] = None,
        creator: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Job]:
        clauses: List[str] = []
        params: List[Any] = []
        if owner is not None:
            clauses.append("owner = ?")
            params.append(owner)
        if enabled is not None:
            clauses.append("enabled = ?")
            params.append(1 if enabled else 0)
        if creator is not None:
            clauses.append("creator = ?")
            params.append(creator)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM jobs{where} ORDER BY next_run_at ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_job(r) for r in rows]

    def due(self, now_unix: int, limit: int = 100) -> List[Job]:
        """Return enabled jobs with next_run_at <= now, ordered by next_run_at."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM jobs
                WHERE enabled = 1 AND next_run_at > 0 AND next_run_at <= ?
                ORDER BY next_run_at ASC
                LIMIT ?
                """,
                (now_unix, limit),
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def count_active(self, owner: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE owner = ? AND enabled = 1",
                (owner,),
            ).fetchone()
        return int(row["c"]) if row else 0

    def update(self, job_id: str, **fields: Any) -> Optional[Job]:
        if not fields:
            return self.get(job_id)
        allowed = {
            "owner", "creator", "name", "description", "trigger_type",
            "trigger_spec", "next_run_at", "last_run_at", "run_count",
            "max_runs", "enabled", "action_type", "action_payload",
            "generation", "metadata",
        }
        sets: List[str] = []
        params: List[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"cannot update field {k!r}")
            if k in ("action_payload", "metadata"):
                v = json.dumps(v)
            elif k == "enabled":
                v = 1 if v else 0
            sets.append(f"{k} = ?")
            params.append(v)
        params.append(job_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", params
            )
        return self.get(job_id)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def mark_fired(
        self,
        job_id: str,
        fired_at: int,
        next_run_at: Optional[int],
    ) -> Optional[Job]:
        """Atomically bump run_count/last_run_at and set next_run_at.

        If next_run_at is None, the job is disabled (one-shot exhausted or
        max_runs hit). Callers compute next_run_at from the trigger BEFORE
        calling this, so the store has no trigger-evaluation logic.

        The RLock lets this function call self.get() (which also takes
        the lock) without deadlocking.
        """
        with self._lock:
            job = self.get(job_id)
            if job is None:
                return None
            new_count = job.run_count + 1
            hit_max = job.max_runs is not None and new_count >= job.max_runs
            if next_run_at is None or hit_max:
                next_run_at = 0
                enabled = 0
            else:
                enabled = job.enabled
            self._conn.execute(
                """
                UPDATE jobs
                   SET run_count = ?, last_run_at = ?, next_run_at = ?, enabled = ?
                 WHERE id = ?
                """,
                (new_count, fired_at, next_run_at, enabled, job_id),
            )
            return self.get(job_id)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ─── Row → Job conversion ────────────────────────────────────────────────────


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        owner=row["owner"],
        creator=row["creator"],
        name=row["name"],
        description=row["description"],
        trigger_type=row["trigger_type"],
        trigger_spec=row["trigger_spec"],
        next_run_at=row["next_run_at"],
        last_run_at=row["last_run_at"],
        run_count=row["run_count"],
        max_runs=row["max_runs"],
        enabled=row["enabled"],
        action_type=row["action_type"],
        action_payload=_loads(row["action_payload"]),
        generation=row["generation"],
        created_at=row["created_at"],
        metadata=_loads(row["metadata"]),
    )


def _loads(value: Any) -> Dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        out = json.loads(value)
        return out if isinstance(out, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}
