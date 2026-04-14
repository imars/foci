# src/runtime/arc_data_store.py
"""ArcDataStore — unified, cached data layer for the ARC pipeline.

Routes ALL data through a single SQLite-backed store with content-addressable
caching. Three caches:

  PuzzleCache    puzzle_id           → puzzle JSON (fetched once from GitHub)
  LLMCache       hash(model+prompt)  → LLM response (skips duplicate prompts)
  ScreenerCache  hash(puzzle+ver)    → screener profile (memoized per puzzle)

Goals:
  - Eliminate redundant GitHub fetches and LLM calls
  - Compact disk footprint (single SQLite DB, optional gzip on large blobs)
  - Hit-count tracking for cache effectiveness analysis
  - Easy vacuum/prune/inspect via CLI

The store is a singleton so all agents see the same cached state.
Thread-safe: SQLite handles concurrent readers; we serialize writes.
"""
import gzip
import hashlib
import json
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "arc_store.db"

ARC_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training"

# Auto-refresh thresholds
LLM_CACHE_TTL_DAYS = 30           # LLM responses expire after this
SCREENER_VERSION_FILE = "models/.screener_version"  # mtime tracker
AUTO_VACUUM_THRESHOLD_MB = 100    # auto-vacuum if DB exceeds this
PUZZLE_REFRESH_AGE_DAYS = 365     # puzzles never really expire, but...


def _hash(*parts: str) -> str:
    """Stable short hash over arbitrary string parts."""
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode("utf-8") if isinstance(p, str) else str(p).encode("utf-8"))
    return h.hexdigest()


class ArcDataStore:
    """Unified data store with three content-addressable caches."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS puzzles (
        puzzle_id   TEXT PRIMARY KEY,
        data        TEXT NOT NULL,
        fetched_at  REAL NOT NULL,
        source      TEXT,
        hit_count   INTEGER DEFAULT 0,
        last_hit    REAL
    );

    CREATE TABLE IF NOT EXISTS llm_cache (
        cache_key       TEXT PRIMARY KEY,
        model           TEXT NOT NULL,
        prompt_preview  TEXT,
        prompt_length   INTEGER,
        response        TEXT NOT NULL,
        response_length INTEGER,
        created_at      REAL NOT NULL,
        hit_count       INTEGER DEFAULT 0,
        last_hit        REAL,
        elapsed_s       REAL
    );

    CREATE TABLE IF NOT EXISTS screener_cache (
        cache_key        TEXT PRIMARY KEY,
        puzzle_id        TEXT NOT NULL,
        screener_version TEXT NOT NULL,
        profile          TEXT NOT NULL,
        created_at       REAL NOT NULL,
        hit_count        INTEGER DEFAULT 0
    );

    CREATE INDEX IF NOT EXISTS idx_llm_created ON llm_cache(created_at);
    CREATE INDEX IF NOT EXISTS idx_llm_model   ON llm_cache(model);
    CREATE INDEX IF NOT EXISTS idx_screener_pid ON screener_cache(puzzle_id);
    """

    def __init__(self, db_path: Path = DB_PATH, auto_refresh: bool = True):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        if auto_refresh:
            self.auto_refresh()

    def refresh(self) -> Dict[str, Any]:
        """Public alias for auto_refresh — call after sensitive ops."""
        return self.auto_refresh()

    def auto_refresh(self) -> Dict[str, Any]:
        """Run automatic cache maintenance.

        - Expire LLM cache entries older than LLM_CACHE_TTL_DAYS
        - Invalidate screener cache if any screener .pth has changed
        - Auto-vacuum if DB exceeds AUTO_VACUUM_THRESHOLD_MB
        """
        actions = {}

        # 1. Expire stale LLM entries
        cutoff = time.time() - LLM_CACHE_TTL_DAYS * 86400
        with self._lock:
            with self._conn() as conn:
                cursor = conn.execute(
                    "DELETE FROM llm_cache WHERE created_at < ?",
                    (cutoff,),
                )
                expired = cursor.rowcount
                conn.commit()
        if expired > 0:
            actions["llm_expired"] = expired

        # 2. Invalidate screener cache if version changed
        current_version = self._compute_screener_version()
        stored_version_path = PROJECT_ROOT / SCREENER_VERSION_FILE
        stored_version = ""
        if stored_version_path.exists():
            try:
                stored_version = stored_version_path.read_text().strip()
            except Exception:
                pass

        if current_version and current_version != stored_version:
            n = self.invalidate_screener_cache()
            stored_version_path.parent.mkdir(parents=True, exist_ok=True)
            stored_version_path.write_text(current_version)
            if n > 0:
                actions["screener_invalidated"] = n
            actions["screener_version"] = current_version[:12]

        # 3. Auto-vacuum if DB is large
        if self.db_path.exists():
            size_mb = self.db_path.stat().st_size / (1024 * 1024)
            if size_mb > AUTO_VACUUM_THRESHOLD_MB:
                self.vacuum()
                actions["vacuumed"] = round(size_mb, 1)

        return actions

    @staticmethod
    def _compute_screener_version() -> str:
        """Hash the mtimes of all screener model files."""
        screener_files = [
            "complexity_estimator.pth",
            "puzzle_type_classifier.pth",
            "symmetry_detector.pth",
            "dimension_change_detector.pth",
            "concept_transformer.pth",
        ]
        h = hashlib.sha1()
        models_dir = PROJECT_ROOT / "models"
        for name in screener_files:
            path = models_dir / name
            if path.exists():
                h.update(f"{name}:{path.stat().st_mtime}".encode())
        return h.hexdigest()[:12]

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._conn() as conn:
                conn.executescript(self.SCHEMA)
                conn.commit()

    # ----- PuzzleCache -----

    def get_puzzle(self, puzzle_id: str,
                   force_refresh: bool = False) -> dict:
        """Get puzzle JSON, fetching from GitHub on cache miss.

        Cached forever (puzzle data is immutable).
        """
        if not force_refresh:
            with self._lock:
                with self._conn() as conn:
                    row = conn.execute(
                        "SELECT data FROM puzzles WHERE puzzle_id = ?",
                        (puzzle_id,),
                    ).fetchone()
                    if row:
                        # Update hit stats
                        conn.execute(
                            "UPDATE puzzles SET hit_count = hit_count + 1, "
                            "last_hit = ? WHERE puzzle_id = ?",
                            (time.time(), puzzle_id),
                        )
                        conn.commit()
                        return json.loads(row["data"])

        # Cache miss: fetch from GitHub
        url = f"{ARC_BASE}/{puzzle_id}.json"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode())

        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO puzzles "
                    "(puzzle_id, data, fetched_at, source) VALUES (?, ?, ?, ?)",
                    (puzzle_id, json.dumps(data), time.time(), "github"),
                )
                conn.commit()

        return data

    def has_puzzle(self, puzzle_id: str) -> bool:
        with self._lock:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT 1 FROM puzzles WHERE puzzle_id = ?",
                    (puzzle_id,),
                ).fetchone()
        return row is not None

    # ----- LLMCache -----

    def llm_call(self, llm, prompt: str, model_name: str = "",
                 cache_key: Optional[str] = None,
                 use_cache: bool = True) -> str:
        """Invoke an LLM with caching.

        Returns the response text. On cache hit, no LLM call is made.
        Cache key defaults to hash(model_name + prompt). Pass an explicit
        cache_key to override (e.g., to bust cache for retry attempts).
        """
        if not model_name:
            model_name = getattr(llm, "model", getattr(llm, "model_name", "unknown"))

        if cache_key is None:
            cache_key = _hash(model_name, prompt)

        if use_cache:
            with self._lock:
                with self._conn() as conn:
                    row = conn.execute(
                        "SELECT response FROM llm_cache WHERE cache_key = ?",
                        (cache_key,),
                    ).fetchone()
                    if row:
                        conn.execute(
                            "UPDATE llm_cache SET hit_count = hit_count + 1, "
                            "last_hit = ? WHERE cache_key = ?",
                            (time.time(), cache_key),
                        )
                        conn.commit()
                        return row["response"]

        # Cache miss: invoke LLM
        start = time.time()
        response_obj = llm.invoke(prompt)
        elapsed = time.time() - start
        response_text = (response_obj.content
                          if hasattr(response_obj, "content")
                          else str(response_obj))

        # Store in cache
        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO llm_cache "
                    "(cache_key, model, prompt_preview, prompt_length, "
                    "response, response_length, created_at, elapsed_s) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (cache_key, model_name, prompt[:200], len(prompt),
                     response_text, len(response_text), time.time(), elapsed),
                )
                conn.commit()

        return response_text

    def llm_cache_lookup(self, model_name: str, prompt: str) -> Optional[str]:
        """Check the cache without invoking the LLM."""
        cache_key = _hash(model_name, prompt)
        with self._lock:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT response FROM llm_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
        return row["response"] if row else None

    # ----- ScreenerCache -----

    def get_screener_profile(self, puzzle_id: str,
                              screener_version: str,
                              compute_fn: Callable[[], dict]) -> dict:
        """Get cached screener profile, computing on miss."""
        cache_key = _hash(puzzle_id, screener_version)
        with self._lock:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT profile FROM screener_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE screener_cache SET hit_count = hit_count + 1 "
                        "WHERE cache_key = ?",
                        (cache_key,),
                    )
                    conn.commit()
                    return json.loads(row["profile"])

        # Cache miss: compute
        profile = compute_fn()

        with self._lock:
            with self._conn() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO screener_cache "
                    "(cache_key, puzzle_id, screener_version, profile, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (cache_key, puzzle_id, screener_version,
                     json.dumps(profile), time.time()),
                )
                conn.commit()

        return profile

    def invalidate_screener_cache(self) -> int:
        """Clear all screener cache entries (after retraining screeners)."""
        with self._lock:
            with self._conn() as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM screener_cache").fetchone()[0]
                conn.execute("DELETE FROM screener_cache")
                conn.commit()
        return count

    # ----- Stats and management -----

    def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        with self._lock:
            with self._conn() as conn:
                # Puzzles
                pz = conn.execute(
                    "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(data)), 0) AS bytes, "
                    "COALESCE(SUM(hit_count), 0) AS hits FROM puzzles"
                ).fetchone()

                # LLM
                llm = conn.execute(
                    "SELECT COUNT(*) AS n, "
                    "COALESCE(SUM(LENGTH(response)), 0) AS bytes, "
                    "COALESCE(SUM(hit_count), 0) AS hits, "
                    "COALESCE(SUM(elapsed_s), 0) AS time_saved "
                    "FROM llm_cache"
                ).fetchone()

                # Screener
                scr = conn.execute(
                    "SELECT COUNT(*) AS n, "
                    "COALESCE(SUM(LENGTH(profile)), 0) AS bytes, "
                    "COALESCE(SUM(hit_count), 0) AS hits FROM screener_cache"
                ).fetchone()

                # Top models
                models = conn.execute(
                    "SELECT model, COUNT(*) AS n, SUM(hit_count) AS hits "
                    "FROM llm_cache GROUP BY model ORDER BY n DESC LIMIT 5"
                ).fetchall()

        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0

        return {
            "db_path": str(self.db_path),
            "db_size_kb": round(db_size / 1024, 1),
            "puzzles": {
                "count": pz["n"],
                "bytes": pz["bytes"],
                "hits": pz["hits"],
            },
            "llm_cache": {
                "count": llm["n"],
                "bytes": llm["bytes"],
                "hits": llm["hits"],
                "time_saved_s": round(llm["time_saved"], 1),
                "by_model": [{"model": m["model"], "n": m["n"],
                              "hits": m["hits"]} for m in models],
            },
            "screener_cache": {
                "count": scr["n"],
                "bytes": scr["bytes"],
                "hits": scr["hits"],
            },
        }

    def vacuum(self) -> None:
        """Reclaim disk space."""
        with self._lock:
            with self._conn() as conn:
                conn.execute("VACUUM")
                conn.commit()

    def prune_llm_cache(self, max_age_days: int = 30) -> int:
        """Delete LLM cache entries older than max_age_days."""
        cutoff = time.time() - max_age_days * 86400
        with self._lock:
            with self._conn() as conn:
                cursor = conn.execute(
                    "DELETE FROM llm_cache WHERE created_at < ? "
                    "AND hit_count = 0",
                    (cutoff,),
                )
                deleted = cursor.rowcount
                conn.commit()
        return deleted

    def prune_unused(self, min_hits: int = 0) -> Dict[str, int]:
        """Delete LLM cache entries with hits below threshold."""
        with self._lock:
            with self._conn() as conn:
                cursor = conn.execute(
                    "DELETE FROM llm_cache WHERE hit_count <= ?",
                    (min_hits,),
                )
                llm_deleted = cursor.rowcount
                conn.commit()
        return {"llm_deleted": llm_deleted}


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_store: Optional[ArcDataStore] = None
_store_lock = threading.Lock()


def get_store() -> ArcDataStore:
    """Return the global ArcDataStore singleton."""
    global _store
    with _store_lock:
        if _store is None:
            _store = ArcDataStore()
        return _store
