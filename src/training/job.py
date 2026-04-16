"""TrainingJob — describes a single training run for the outsourcing router.

A job is fully defined by:
  name         human-readable ID (e.g. "concept_seq2seq", "screener_fleet")
  code_paths   source files that, if changed, should invalidate the cache
  data_path    path to the training corpus file
  config       hyperparameters dict (sorted for stable hashing)
  output_path  where the trained artifact lands after a successful run
  needs_gpu    does this job require GPU compute? (routes around CPU-only providers)
  estimated_hours  conservative estimate for consumption budgeting

The cache key is a stable hash of (code_hashes + data_hash + config_hash).
Identical jobs across providers hit the same cache slot, so training on
Lightning and then re-running locally is a no-op.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TrainingJob:
    name: str
    code_paths: List[Path]
    data_path: Path
    config: Dict[str, Any]
    output_path: Path
    needs_gpu: bool = False
    estimated_hours: float = 0.1  # conservative default for small models
    metadata: Dict[str, Any] = field(default_factory=dict)

    def cache_key(self) -> str:
        """Stable 16-char hex hash of (code + data + config)."""
        h = hashlib.sha256()
        # Code
        for p in sorted(self.code_paths):
            try:
                h.update(p.read_bytes())
            except FileNotFoundError:
                # Missing files are part of the key too (hash the path as a
                # placeholder so different missing files don't collide)
                h.update(f"missing:{p}".encode())
        # Data
        try:
            # For very large data files, hash in chunks
            with open(self.data_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
        except FileNotFoundError:
            h.update(f"missing:{self.data_path}".encode())
        # Config (canonical JSON for stable ordering)
        h.update(json.dumps(self.config, sort_keys=True,
                             default=str).encode())
        return h.hexdigest()[:16]

    def summary(self) -> str:
        return (
            f"TrainingJob(name={self.name!r}, "
            f"cache_key={self.cache_key()}, "
            f"needs_gpu={self.needs_gpu}, "
            f"est_hours={self.estimated_hours})"
        )
