"""Tests for src/learner/metrics/coder_extension_mismatch.py (M2 P2 baseline metric).

Scope: verify the metric correctly classifies a synthetic corpus.
Does NOT depend on the real observation log — that would make CI
non-deterministic.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.learner.metrics.coder_extension_mismatch import (
    LANGUAGE_CUES,
    NICHE_EXTENSIONS,
    _has_language_cue,
    _niche_extension,
    event_matches,
    format_summary,
    measure,
    session_fires,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _event(session_id: str, event_type: str, project_slug: str = "test-project",
           **payload) -> dict:
    return {
        "timestamp": _now_iso(),
        "layer": "L2",
        "event_type": event_type,
        "schema_version": 2,
        "session_id": session_id,
        "turn_id": None,
        "project_slug": project_slug,
        "payload": payload,
        "raw_ref": None,
    }


# ---------------------------------------------------------------------------
# Primitive predicates
# ---------------------------------------------------------------------------

def test_niche_extension_matches_lisp_family():
    assert _niche_extension("out/x/v1/x.lisp") == ".lisp"
    assert _niche_extension("out/x/v1/x.CL") == ".cl"
    assert _niche_extension("out/x/v1/x.scm") == ".scm"
    assert _niche_extension("out/x/v1/x.clj") == ".clj"
    assert _niche_extension("out/x/v1/x.el") == ".el"


def test_niche_extension_rejects_common_extensions():
    assert _niche_extension("out/x/v1/x.py") is None
    assert _niche_extension("out/x/v1/x.html") is None
    assert _niche_extension("out/x/v1/x.js") is None
    assert _niche_extension("") is None
    assert _niche_extension(None or "") is None


def test_has_language_cue_positive_cases():
    assert _has_language_cue("priority_queue_common_lisp")
    assert _has_language_cue("focus", "lisp-math-eval")
    assert _has_language_cue("SCHEME_DIALECT", "some-slug")
    assert _has_language_cue(None, "clojure-project")


def test_has_language_cue_negative_cases():
    assert not _has_language_cue("focus_arithmetic_evaluator", "arithmetic-evaluator")
    assert not _has_language_cue("focus_game_of_life", "conway-game-of-life")
    assert not _has_language_cue(None, None)
    assert not _has_language_cue("", "")


def test_niche_and_cues_lists_stay_in_sync_with_module():
    # Guard against typos on re-import — cheap sanity check that the
    # tuples are non-empty and contain the canonical markers.
    assert ".lisp" in NICHE_EXTENSIONS
    assert "lisp" in LANGUAGE_CUES


# ---------------------------------------------------------------------------
# session_fires — the core predicate
# ---------------------------------------------------------------------------

def test_session_fires_on_true_mismatch():
    """Arithmetic evaluator with no lisp cue anywhere — the P2 session shape."""
    events = [
        _event("bench-expression-evaluator-default-1776714438",
               "architect_decomposition",
               project_slug="arithmetic-evaluator",
               manifest_name="focus_arithmetic_evaluator"),
        _event("bench-expression-evaluator-default-1776714438",
               "build_outcome",
               project_slug="arithmetic-evaluator",
               success=True,
               output_file="out/arithmetic-evaluator/v4/arithmetic-evaluator.lisp"),
    ]
    assert session_fires(events) is True


def test_session_does_not_fire_when_slug_carries_cue():
    """Lisp-variant bench — lisp in project_slug justifies the .lisp output."""
    events = [
        _event("bench-fizzbuzz-lisp-1776712421",
               "architect_decomposition",
               project_slug="lisp-fizzbuzz",
               manifest_name="focus_fizzbuzz"),
        _event("bench-fizzbuzz-lisp-1776712421",
               "build_outcome",
               project_slug="lisp-fizzbuzz",
               success=True,
               output_file="out/lisp-fizzbuzz/v1/lisp-fizzbuzz.lisp"),
    ]
    assert session_fires(events) is False


def test_session_does_not_fire_when_manifest_carries_cue():
    """priority_queue_common_lisp manifest clears the session even if slug is generic."""
    events = [
        _event("bench-priority-queue-lisp-1776714295",
               "architect_decomposition",
               project_slug="priority-queue",
               manifest_name="priority_queue_common_lisp"),
        _event("bench-priority-queue-lisp-1776714295",
               "build_outcome",
               project_slug="priority-queue",
               success=True,
               output_file="out/priority-queue/v3/priority-queue.lisp"),
    ]
    assert session_fires(events) is False


def test_session_does_not_fire_on_html_output():
    """Common-extension output never trips the metric, even without a cue."""
    events = [
        _event("html-session",
               "architect_decomposition",
               project_slug="pomodoro",
               manifest_name="focus_pomodoro"),
        _event("html-session",
               "build_outcome",
               project_slug="pomodoro",
               success=True,
               output_file="out/pomodoro/v1/pomodoro.html"),
    ]
    assert session_fires(events) is False


def test_session_does_not_fire_without_architect_event():
    """Sessions that never reached the architect can't be judged; skip them."""
    events = [
        _event("no-arch-session",
               "build_outcome",
               project_slug="arithmetic-evaluator",
               success=True,
               output_file="out/arithmetic-evaluator/v1/x.lisp"),
    ]
    assert session_fires(events) is False


def test_session_does_not_fire_without_build_outcome():
    """Sessions that never reached a build_outcome can't be judged either."""
    events = [
        _event("no-build-session",
               "architect_decomposition",
               project_slug="arithmetic-evaluator",
               manifest_name="focus_arithmetic_evaluator"),
    ]
    assert session_fires(events) is False


# ---------------------------------------------------------------------------
# event_matches — per-event classifier used by M3 historical slicer
# ---------------------------------------------------------------------------

def test_event_matches_flags_mismatch_build_outcome():
    e = _event("x", "build_outcome",
               project_slug="arithmetic-evaluator",
               success=True,
               output_file="out/arithmetic-evaluator/v1/x.lisp")
    assert event_matches(e) is True


def test_event_matches_clears_build_outcome_with_cue_in_slug():
    e = _event("x", "build_outcome",
               project_slug="lisp-fizzbuzz",
               success=True,
               output_file="out/lisp-fizzbuzz/v1/x.lisp")
    assert event_matches(e) is False


def test_event_matches_ignores_non_build_outcome():
    e = _event("x", "coder_run",
               project_slug="arithmetic-evaluator",
               output_file="out/arithmetic-evaluator/v1/x.lisp")
    assert event_matches(e) is False


def test_event_matches_ignores_common_extensions():
    e = _event("x", "build_outcome",
               project_slug="pomodoro",
               success=True,
               output_file="out/pomodoro/v1/x.html")
    assert event_matches(e) is False


def test_event_matches_missing_payload():
    assert event_matches({"event_type": "build_outcome"}) is False
    assert event_matches(
        {"event_type": "build_outcome", "payload": {"output_file": None}}
    ) is False


def test_event_matches_false_positive_vs_session_level():
    """Demonstrates the per-event / session-level asymmetry documented
    on ``event_matches``. A session whose manifest_name carries a Lisp
    cue but whose project_slug is generic will be FLAGGED by the
    per-event classifier (slug has no cue → mismatch) but CLEARED by
    session-level ``session_fires`` (manifest has cue → not a
    mismatch). The harness should prefer ``measure()`` for authoritative
    rates; this test locks the asymmetry in so the docstring stays
    honest.
    """
    build_event = _event(
        "priority-queue-session", "build_outcome",
        project_slug="priority-queue",  # generic slug, no cue
        success=True,
        output_file="out/priority-queue/v1/priority-queue.lisp",
    )
    arch_event = _event(
        "priority-queue-session", "architect_decomposition",
        project_slug="priority-queue",
        manifest_name="priority_queue_common_lisp",  # cue IS in manifest
    )
    # Per-event classifier: flags (it can't see the manifest).
    assert event_matches(build_event) is True
    # Session-level: clears (manifest carries the cue).
    assert session_fires([arch_event, build_event]) is False


# ---------------------------------------------------------------------------
# measure() over a synthetic log
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_log(tmp_path: Path) -> Path:
    """Four sessions:
      - A: P2-shape mismatch (arithmetic evaluator, no cue)
      - B: conway-style slug without cue (mismatch, even if user meant lisp)
      - C: properly-routed lisp-fizzbuzz (cue in slug, no fire)
      - D: HTML output — unrelated (no fire)
      - E: .lisp output but never reached architect (excluded from denominator)
    """
    log_dir = tmp_path / "observations" / "2026-04"
    log_dir.mkdir(parents=True)
    log = log_dir / "events.jsonl"
    records = [
        # A — mismatch
        _event("sess-a", "architect_decomposition",
               project_slug="arithmetic-evaluator",
               manifest_name="focus_arithmetic_evaluator"),
        _event("sess-a", "build_outcome",
               project_slug="arithmetic-evaluator",
               success=True,
               output_file="out/arithmetic-evaluator/v4/arithmetic-evaluator.lisp"),
        # B — mismatch (slug generator dropped the cue)
        _event("sess-b", "architect_decomposition",
               project_slug="conway-game-of-life",
               manifest_name="focus_game_of_life"),
        _event("sess-b", "build_outcome",
               project_slug="conway-game-of-life",
               success=True,
               output_file="out/conway-game-of-life/v5/conway-game-of-life.lisp"),
        # C — properly routed (cue in slug)
        _event("sess-c", "architect_decomposition",
               project_slug="lisp-fizzbuzz",
               manifest_name="focus_fizzbuzz"),
        _event("sess-c", "build_outcome",
               project_slug="lisp-fizzbuzz",
               success=True,
               output_file="out/lisp-fizzbuzz/v1/lisp-fizzbuzz.lisp"),
        # D — HTML, outside the class
        _event("sess-d", "architect_decomposition",
               project_slug="pomodoro",
               manifest_name="focus_pomodoro"),
        _event("sess-d", "build_outcome",
               project_slug="pomodoro",
               success=True,
               output_file="out/pomodoro/v1/pomodoro.html"),
        # E — no architect event, excluded from denominator
        _event("sess-e", "build_outcome",
               project_slug="arithmetic-evaluator",
               success=True,
               output_file="out/arithmetic-evaluator/v1/x.lisp"),
    ]
    with open(log, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return tmp_path / "observations"


def test_measure_counts_mismatches_with_sharpened_denominator(synthetic_log: Path):
    r = measure(window="30d", log_paths=[str(synthetic_log)])
    # A, B, C all reached architect + niche output → denominator 3.
    # D is HTML, excluded. E has no architect, excluded.
    assert r["sessions_architect_niche_output"] == 3
    # A and B are mismatches; C clears via cue.
    assert r["sessions_mismatch"] == 2
    assert r["regression_rate"] == pytest.approx(2 / 3, rel=1e-3)
    assert sorted(r["mismatch_session_ids"]) == ["sess-a", "sess-b"]


def test_measure_empty_log(tmp_path: Path):
    empty = tmp_path / "observations"
    empty.mkdir()
    r = measure(window="30d", log_paths=[str(empty)])
    assert r["sessions_total"] == 0
    assert r["sessions_architect_niche_output"] == 0
    assert r["sessions_mismatch"] == 0
    assert r["regression_rate"] == 0.0


def test_measure_ignores_when_no_manifest_extension_set(tmp_path: Path):
    """A session whose architect event has no manifest_name but a niche
    output still counts — absence of a cue is the predicate. A session
    whose output extension is benign (.html) never counts."""
    log_dir = tmp_path / "observations" / "2026-04"
    log_dir.mkdir(parents=True)
    log = log_dir / "events.jsonl"
    records = [
        # Architect + HTML output — no niche extension, no fire.
        _event("html-only", "architect_decomposition",
               project_slug="demo",
               manifest_name=""),
        _event("html-only", "build_outcome",
               project_slug="demo",
               success=True,
               output_file="out/demo/v1/demo.html"),
    ]
    with open(log, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    r = measure(window="30d", log_paths=[str(tmp_path / "observations")])
    assert r["sessions_architect_niche_output"] == 0
    assert r["sessions_mismatch"] == 0
    assert r["regression_rate"] == 0.0


def test_format_summary_shape(synthetic_log: Path):
    r = measure(window="30d", log_paths=[str(synthetic_log)])
    s = format_summary(r)
    assert "window=30d" in s
    assert "sessions_architect_niche_output=3" in s
    assert "sessions_mismatch=2" in s
    assert "regression_rate=" in s
