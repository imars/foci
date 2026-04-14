# src/transformers/telemetry.py
"""Transformer activity telemetry — shared event log for the fleet.

Every transformer build, screener invocation, and solver inference gets
logged here. The Analyst reads this log to produce activity reports.
"""
import json
import time
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

_MAX_EVENTS = 500
_LOG_PATH = Path("data/transformer_activity.json")
_lock = Lock()
_events: deque = deque(maxlen=_MAX_EVENTS)


def log_event(event_type: str, name: str, **fields) -> None:
    """Record a transformer event.

    event_type: "build" | "train" | "screen" | "predict" | "error"
    name: model/screener name
    fields: arbitrary metric fields (accuracy, loss, confidence, elapsed_s, etc.)
    """
    with _lock:
        event = {
            "ts": round(time.time(), 2),
            "type": event_type,
            "name": name,
            **fields,
        }
        _events.append(event)


def get_events(limit: int = 50,
               event_type: Optional[str] = None,
               name_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read recent events, optionally filtered."""
    with _lock:
        items = list(_events)

    if event_type:
        items = [e for e in items if e["type"] == event_type]
    if name_filter:
        items = [e for e in items if name_filter in e.get("name", "")]

    return items[-limit:]


def clear() -> None:
    with _lock:
        _events.clear()


def persist() -> None:
    """Dump events to disk for Analyst cross-session review."""
    with _lock:
        _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_LOG_PATH, "w") as f:
            json.dump(list(_events), f, indent=2)


def summary() -> Dict[str, Any]:
    """Aggregate stats over recent events."""
    with _lock:
        items = list(_events)

    if not items:
        return {"total": 0}

    by_type: Dict[str, int] = {}
    by_name: Dict[str, int] = {}
    durations: List[float] = []
    accuracies: List[float] = []
    confidences: List[float] = []
    errors = 0

    for e in items:
        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        by_name[e["name"]] = by_name.get(e["name"], 0) + 1
        if "elapsed_s" in e:
            durations.append(e["elapsed_s"])
        if "accuracy" in e:
            accuracies.append(e["accuracy"])
        if "confidence" in e:
            confidences.append(e["confidence"])
        if e["type"] == "error":
            errors += 1

    stats = {
        "total": len(items),
        "by_type": by_type,
        "by_name": by_name,
        "errors": errors,
    }
    if durations:
        stats["avg_duration_s"] = round(sum(durations) / len(durations), 2)
        stats["max_duration_s"] = round(max(durations), 2)
    if accuracies:
        stats["avg_accuracy"] = round(sum(accuracies) / len(accuracies), 3)
    if confidences:
        stats["avg_confidence"] = round(sum(confidences) / len(confidences), 3)

    return stats
