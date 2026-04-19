"""Slug-aware path resolver tests.

Regression coverage for the "slug-vs-mention drift" bug observed on
the pomodoro E2E (worktree unruffled-franklin-e0284b, 2026-04-19):
the pipeline wrote ``out/pomodoro-timer-v1/v8/pomodoro-timer-v1.html``
but the user mentioned ``out/pomodoro/v1/pomodoro.html``. The old
tools trusted the literal path and Loki lost track of its own build.
"""
import os
from pathlib import Path

import pytest

from src.skills.slug_resolver import resolve_out_path, _candidate_score
from src.runtime.pa_runtime import _strip_version_suffix


@pytest.mark.parametrize("raw,expected", [
    ("pomodoro-timer-v1", "pomodoro-timer"),
    ("pomodoro-timer-v12", "pomodoro-timer"),
    ("pomodoro-timer", "pomodoro-timer"),
    ("snake-game-v2", "snake-game"),
    # Only a trailing suffix is stripped — internal -v1 stays.
    ("v1-engine", "v1-engine"),
    ("foo-v1-bar", "foo-v1-bar"),
    ("", ""),
])
def test_strip_version_suffix(raw, expected):
    assert _strip_version_suffix(raw) == expected


@pytest.fixture
def slug_registry(tmp_path, monkeypatch):
    """Stand up a fake ``out/`` with a realistic slug directory."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pomodoro-timer-v1").mkdir()
    (out / "pomodoro-timer-v1" / "v8").mkdir()
    target = out / "pomodoro-timer-v1" / "v8" / "pomodoro-timer-v1.html"
    target.write_text("<html>pomodoro</html>", encoding="utf-8")
    return tmp_path


def test_literal_path_unchanged_when_exists(slug_registry):
    resolved = resolve_out_path("out/pomodoro-timer-v1")
    assert resolved.corrected is False
    assert resolved.path == Path("out/pomodoro-timer-v1")


def test_drifted_mention_resolves_to_real_slug(slug_registry):
    resolved = resolve_out_path("out/pomodoro")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-timer-v1")
    assert "pomodoro-timer-v1" in resolved.correction_note
    assert "you mentioned out/pomodoro" in resolved.correction_note


def test_drifted_mention_with_tail_preserves_tail(slug_registry):
    resolved = resolve_out_path("out/pomodoro/v1/pomodoro.html")
    assert resolved.corrected is True
    # Tail (v1/pomodoro.html) is preserved; slug is rewritten.
    assert resolved.path == Path("out/pomodoro-timer-v1/v1/pomodoro.html")


def test_bare_slug_mention_accepted(slug_registry):
    resolved = resolve_out_path("pomodoro")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-timer-v1")


def test_most_recent_wins_on_multiple_candidates(slug_registry, tmp_path):
    older = tmp_path / "out" / "pomodoro-kitchen"
    older.mkdir()
    # Force the older dir to actually have an older mtime.
    old_ts = (tmp_path / "out" / "pomodoro-timer-v1").stat().st_mtime - 10_000
    os.utime(older, (old_ts, old_ts))
    resolved = resolve_out_path("out/pomodoro")
    assert resolved.corrected is True
    assert resolved.path.parts[1] == "pomodoro-timer-v1"


def test_no_match_returns_literal(slug_registry):
    resolved = resolve_out_path("out/completely-unrelated")
    assert resolved.corrected is False
    assert resolved.path == Path("out/completely-unrelated")


def test_preferred_slug_breaks_near_ties(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "pomodoro-alpha").mkdir()
    (out / "pomodoro-beta").mkdir()
    # Both have identical token-overlap with "pomodoro"; the preferred
    # slug (typically the session's last task_slug) must win.
    resolved = resolve_out_path("out/pomodoro",
                                preferred_slug="pomodoro-beta")
    assert resolved.corrected is True
    assert resolved.path == Path("out/pomodoro-beta")


def test_score_exact_match_is_one():
    assert _candidate_score("pomodoro-timer", "pomodoro-timer") == 1.0


def test_score_zero_on_no_overlap():
    assert _candidate_score("pomodoro", "snake-game") == 0.0


def test_score_partial_overlap_between_zero_and_one():
    score = _candidate_score("pomodoro", "pomodoro-timer-v1")
    assert 0 < score < 1


def test_missing_out_root_is_graceful(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no out/ directory exists
    resolved = resolve_out_path("out/anything")
    assert resolved.corrected is False
    assert resolved.path == Path("out/anything")
