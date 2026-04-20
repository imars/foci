"""Tests for src/learner/metrics/output_file_exists.py (M2 baseline metric).

Scope: verify the metric correctly classifies a synthetic corpus.
Does NOT depend on the real observation log — that would make CI
non-deterministic.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.learner.metrics.output_file_exists import (
    SIGNATURE_RE,
    event_matches,
    measure,
    format_summary,
)


# ---------------------------------------------------------------------------
# Signature matcher
# ---------------------------------------------------------------------------

def test_signature_re_canonical():
    sig = "TESTER FEEDBACK: Output file display-tex.html does not exist. Coder must create it."
    assert SIGNATURE_RE.search(sig)


def test_signature_re_case_insensitive():
    assert SIGNATURE_RE.search("output file foo.html Does Not Exist")


def test_signature_re_rejects_unrelated():
    assert not SIGNATURE_RE.search("FileNotFoundError: config.yaml")
    assert not SIGNATURE_RE.search("output written to display-tex.html")


def test_event_matches_only_tester_verdict():
    # Non-tester events never match, even if the text appears in payload.
    e = {"event_type": "coder_run", "payload": {"error_sig": "Output file X does not exist"}}
    assert not event_matches(e)
    e = {"event_type": "tester_verdict", "payload": {"error_sig": "Output file X does not exist"}}
    assert event_matches(e)


def test_event_matches_missing_payload():
    assert not event_matches({"event_type": "tester_verdict"})
    assert not event_matches({"event_type": "tester_verdict", "payload": {}})
    assert not event_matches({"event_type": "tester_verdict", "payload": {"error_sig": None}})


# ---------------------------------------------------------------------------
# measure() over a synthetic log
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _event(session_id: str, event_type: str, **payload) -> dict:
    return {
        "timestamp": _now_iso(),
        "layer": "L2",
        "event_type": event_type,
        "schema_version": 1,
        "session_id": session_id,
        "turn_id": None,
        "project_slug": "test-project",
        "payload": payload,
        "raw_ref": None,
    }


@pytest.fixture
def synthetic_log(tmp_path: Path) -> Path:
    """Three sessions: two with the regression, one clean."""
    log_dir = tmp_path / "observations" / "2026-04"
    log_dir.mkdir(parents=True)
    log = log_dir / "events.jsonl"
    records = [
        # Session A — regression
        _event("sess-a", "tester_verdict", success=False,
               error_sig="Output file foo.html does not exist. Coder must create it."),
        _event("sess-a", "tester_verdict", success=True),
        # Session B — regression
        _event("sess-b", "tester_verdict", success=False,
               error_sig="TESTER FEEDBACK: Output file bar.html does not exist."),
        # Session C — clean (failure unrelated to output file)
        _event("sess-c", "tester_verdict", success=False,
               error_sig="SyntaxError: Unexpected token"),
        _event("sess-c", "tester_verdict", success=True),
    ]
    with open(log, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return tmp_path / "observations"


def test_measure_counts_regression_sessions(synthetic_log: Path):
    r = measure(window="30d", log_paths=[str(synthetic_log)])
    assert r["sessions_total"] == 3
    assert r["sessions_with_regression"] == 2
    assert r["regression_rate"] == pytest.approx(2 / 3, rel=1e-3)


def test_measure_empty_log(tmp_path: Path):
    empty = tmp_path / "observations"
    empty.mkdir()
    r = measure(window="30d", log_paths=[str(empty)])
    assert r["sessions_total"] == 0
    assert r["sessions_with_regression"] == 0
    assert r["regression_rate"] == 0.0


def test_format_summary_shape(synthetic_log: Path):
    r = measure(window="30d", log_paths=[str(synthetic_log)])
    s = format_summary(r)
    assert "window=30d" in s
    assert "sessions_total=3" in s
    assert "sessions_with_regression=2" in s
    assert "regression_rate=" in s
