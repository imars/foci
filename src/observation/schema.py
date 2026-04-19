# src/observation/schema.py
"""Observation record schema + append-only JSONL writer (M0).

Design doc: docs/design/self_improvement_loop.md (§6 schema, §8 M0).

Contract:
  - Append-only. One JSON object per line. UTF-8. Month-partitioned.
  - Records are small: lengths/hashes/pointers, not raw bodies.
  - `raw_ref` points at existing session archives that are already
    retention-governed (see src/memory/session_store.py). We never
    inline transcripts or file contents here.
  - `schema_version` starts at 1. Evolve additively: new optional
    fields only. Never change the meaning of an existing field.
  - Writing must NEVER raise. `record()` catches all exceptions and
    logs to stderr; a broken observation path must not break behaviour.
"""
from __future__ import annotations

import enum
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union


SCHEMA_VERSION = 1

# Default subdirectory under the active slate's data root. Sits
# alongside sessions.json so retention policy
# (feedback_session_retention.md) applies uniformly — observations
# reference session archives via raw_ref. The full path is resolved
# at write-time via slate_data_dir() so a `--slate` switch before
# singleton creation routes observations into the correct slate.
DEFAULT_OBSERVATION_SUBDIR = "observations"

# Legacy alias; prefer DEFAULT_OBSERVATION_SUBDIR + slate_data_dir().
DEFAULT_OBSERVATION_ROOT = Path("data") / DEFAULT_OBSERVATION_SUBDIR


class Layer(str, enum.Enum):
    """Which layer produced the observation. See design doc §3."""
    L0 = "L0"   # CLI completion (single-shot, thin context)
    L1 = "L1"   # Gold-mode conversational planner
    L2 = "L2"   # auto-coding pipeline (architect/coder/tester)


class EventType(str, enum.Enum):
    """Enumerated event kinds. Add new values, never rename."""
    # L0
    CLI_COMPLETION = "cli_completion"
    # L1
    USER_UTTERANCE = "user_utterance"
    DISPATCHED_TASK = "dispatched_task"
    BUILD_OUTCOME = "build_outcome"
    USER_NEXT_ACTION = "user_next_action"
    # L2
    ARCHITECT_DECOMPOSITION = "architect_decomposition"
    CODER_RUN = "coder_run"
    TESTER_VERDICT = "tester_verdict"
    COMPOSITION_STEP = "composition_step"


@dataclass
class Observation:
    """One row in the observation log.

    `sub_project` is reserved for the sub-project proposal
    (per_concept_sub_projects.md) — it's nullable now and stays nullable
    until that proposal lands. Keeping the slot ensures we don't need a
    schema migration when it does.
    """
    timestamp: str                              # ISO 8601 UTC (ends with Z)
    layer: str                                  # Layer.value
    event_type: str                             # EventType.value
    schema_version: int = SCHEMA_VERSION
    session_id: Optional[str] = None            # from session_store when available
    turn_id: Optional[str] = None               # task_id for L1/L2; null for L0
    project_slug: Optional[str] = None          # out/<slug>/ slug when known
    sub_project: Optional[str] = None           # reserved — always null in M0
    payload: Dict[str, Any] = field(default_factory=dict)
    raw_ref: Optional[str] = None               # pointer to session archive

    def to_jsonl(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=_json_default)

    @classmethod
    def from_json(cls, line: str) -> "Observation":
        data = json.loads(line)
        return cls(**data)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    # Anything else: last-resort stringify so a hostile payload value
    # can't sink the whole write.
    return str(obj)


def utcnow() -> str:
    """ISO-8601 UTC timestamp with microsecond precision, Z-suffixed."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def prompt_shape_hash(template: str) -> str:
    """Hash a prompt template for calibration mining.

    Hash the *template shape* (the structural prompt text) — never the
    user's substituted content. 16 hex chars is plenty to distinguish
    prompt shapes without embedding raw text.
    """
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]


class ObservationWriter:
    """Append-only JSONL writer, month-partitioned.

    Thread-unsafe by design: file appends on POSIX are atomic up to
    PIPE_BUF for small writes, and observation records are small
    (<4KB in practice). Cross-process concurrency is acceptable for M0.
    """

    def __init__(self, root: Optional[Union[str, Path]] = None):
        # An explicit root or the env override is resolved once and
        # pinned. The default (None, no env) defers resolution to
        # write-time so `--slate` switches route into the right place.
        env_root = os.environ.get("FOCI_OBSERVATION_ROOT")
        if root is not None:
            self._pinned_root: Optional[Path] = Path(root)
        elif env_root:
            self._pinned_root = Path(env_root)
        else:
            self._pinned_root = None

    @property
    def root(self) -> Path:
        if self._pinned_root is not None:
            return self._pinned_root
        try:
            from src.config.slate import slate_data_dir
            return slate_data_dir() / DEFAULT_OBSERVATION_SUBDIR
        except Exception:
            return Path(DEFAULT_OBSERVATION_ROOT)

    def path_for(self, when: Optional[datetime] = None) -> Path:
        when = when or datetime.now(timezone.utc)
        return self.root / when.strftime("%Y-%m") / "events.jsonl"

    def write(self, obs: Observation) -> None:
        """Append one record. Any failure is logged and swallowed."""
        try:
            path = self.path_for()
            path.parent.mkdir(parents=True, exist_ok=True)
            line = obs.to_jsonl()
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as e:
            # Never propagate. M0 is plumbing; logging must not
            # disrupt the hot path. Print once to stderr and move on.
            print(
                f"⚠️ [observation] write failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )


_default_writer: Optional[ObservationWriter] = None


def get_writer() -> ObservationWriter:
    """Lazy singleton. Respects FOCI_OBSERVATION_ROOT at first call."""
    global _default_writer
    if _default_writer is None:
        _default_writer = ObservationWriter()
    return _default_writer


def set_default_writer(writer: ObservationWriter) -> None:
    """Override the singleton — primarily for tests."""
    global _default_writer
    _default_writer = writer


def reset_default_writer() -> None:
    """Drop the singleton — next get_writer() call rebuilds it."""
    global _default_writer
    _default_writer = None


def record(
    layer: Union[Layer, str],
    event_type: Union[EventType, str],
    *,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    project_slug: Optional[str] = None,
    sub_project: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    raw_ref: Optional[str] = None,
) -> None:
    """Write one observation. Never raises.

    This is the single entry point callers use. If the writer throws
    for any reason (disk full, perms, serialization oddity) it is
    logged to stderr and the call returns silently.
    """
    try:
        obs = Observation(
            timestamp=utcnow(),
            layer=layer.value if isinstance(layer, Layer) else str(layer),
            event_type=(
                event_type.value if isinstance(event_type, EventType)
                else str(event_type)
            ),
            session_id=session_id,
            turn_id=turn_id,
            project_slug=project_slug,
            sub_project=sub_project,
            payload=dict(payload or {}),
            raw_ref=raw_ref,
        )
        get_writer().write(obs)
    except Exception as e:
        print(
            f"⚠️ [observation] record failed: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
