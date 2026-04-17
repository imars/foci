"""TrainingCache — disk-backed artifact cache keyed by TrainingJob.cache_key.

Layout:
    data/training_cache/
        <cache_key>/
            artifact            the trained model file or tar
            meta.json           job name, config, timestamp, provider, elapsed_s

A cache hit on re-run means zero compute — whether the previous run was
local, Lightning, Kaggle, or GitHub Actions. This is the single biggest
efficiency win of the outsourcing layer: shared cache across providers.

The cache never evicts automatically — artifacts are small and cheap,
and losing a cached model means paying GPU-hours to regenerate. Manual
cleanup via `./tools/arc/arc.py train-cache --prune` when the directory gets big.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


_DEFAULT_CACHE_DIR = (
    Path(__file__).resolve().parent.parent.parent / "data" / "training_cache"
)


@dataclass
class CacheEntry:
    cache_key: str
    job_name: str
    artifact_path: Path
    provider: str
    created_at: float
    elapsed_s: float
    config: Dict[str, Any] = field(default_factory=dict)


class TrainingCache:
    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, cache_key: str) -> Path:
        return self.cache_dir / cache_key

    # ---------------------------------------------------------------- #
    # Reads
    # ---------------------------------------------------------------- #

    def has(self, cache_key: str) -> bool:
        return (self._entry_dir(cache_key) / "artifact").exists()

    def get(self, cache_key: str) -> Optional[CacheEntry]:
        d = self._entry_dir(cache_key)
        meta_path = d / "meta.json"
        artifact_path = d / "artifact"
        if not (meta_path.exists() and artifact_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            return None
        return CacheEntry(
            cache_key=cache_key,
            job_name=meta.get("job_name", "?"),
            artifact_path=artifact_path,
            provider=meta.get("provider", "?"),
            created_at=float(meta.get("created_at", 0)),
            elapsed_s=float(meta.get("elapsed_s", 0)),
            config=meta.get("config", {}) or {},
        )

    def list_entries(self) -> List[CacheEntry]:
        entries: List[CacheEntry] = []
        if not self.cache_dir.exists():
            return entries
        for d in sorted(self.cache_dir.iterdir()):
            if not d.is_dir():
                continue
            e = self.get(d.name)
            if e is not None:
                entries.append(e)
        return entries

    # ---------------------------------------------------------------- #
    # Writes
    # ---------------------------------------------------------------- #

    def put(self,
             cache_key: str,
             job_name: str,
             artifact_src: Path,
             provider: str,
             elapsed_s: float,
             config: Optional[Dict[str, Any]] = None) -> CacheEntry:
        """Atomic copy-then-rename of the artifact into the cache."""
        d = self._entry_dir(cache_key)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "artifact.tmp"
        dest = d / "artifact"
        shutil.copy2(artifact_src, tmp)
        tmp.replace(dest)
        meta = {
            "job_name": job_name,
            "provider": provider,
            "created_at": time.time(),
            "elapsed_s": elapsed_s,
            "config": config or {},
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return CacheEntry(
            cache_key=cache_key,
            job_name=job_name,
            artifact_path=dest,
            provider=provider,
            created_at=meta["created_at"],
            elapsed_s=elapsed_s,
            config=config or {},
        )

    def prune(self, keep_last_n: Optional[int] = None) -> int:
        """Remove cache entries beyond the most-recent N (by created_at).

        With keep_last_n=None, no-op. Returns count removed.
        """
        if keep_last_n is None:
            return 0
        entries = sorted(
            self.list_entries(),
            key=lambda e: e.created_at,
            reverse=True,
        )
        to_remove = entries[keep_last_n:]
        for e in to_remove:
            shutil.rmtree(self._entry_dir(e.cache_key), ignore_errors=True)
        return len(to_remove)
