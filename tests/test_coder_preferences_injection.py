"""Tests for must_preserve / must_avoid / dislike injection into the
coder's incremental prompt.

Design: docs/design/per_version_likes.md §2.3 item 1, §2.7.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    return tmp_path


def _make_coder():
    from src.agents.coder import CoderAgent
    coder = CoderAgent.__new__(CoderAgent)
    coder.config = MagicMock()
    coder.config.get = MagicMock(return_value=None)
    coder.file_skill = MagicMock()
    return coder


def test_no_preferences_means_no_block(tmp_cwd):
    """With nothing configured, the preferences block should not
    appear — we don't carry empty sections into the coder prompt.
    """
    coder = _make_coder()
    state = {"task_slug": "foo", "sub_project": None}
    prompt = coder._build_incremental_prompt(
        user_request="change the color",
        target_filename="foo.html",
        existing_code="<html></html>",
        tester_feedback="",
        state=state,
    )
    assert "USER PREFERENCES" not in prompt


def test_must_preserve_appears_in_prompt(tmp_cwd):
    coder = _make_coder()
    from src.skills.likes import add_preference
    add_preference("foo", "dark theme", kind="preserve")

    state = {"task_slug": "foo", "sub_project": None}
    prompt = coder._build_incremental_prompt(
        user_request="change X",
        target_filename="foo.html",
        existing_code="<html></html>",
        tester_feedback="",
        state=state,
    )
    assert "USER PREFERENCES" in prompt
    assert "MUST PRESERVE" in prompt
    assert "dark theme" in prompt


def test_must_avoid_appears_in_prompt(tmp_cwd):
    coder = _make_coder()
    from src.skills.likes import add_preference
    add_preference("foo", "Solve button", kind="avoid")

    state = {"task_slug": "foo", "sub_project": None}
    prompt = coder._build_incremental_prompt(
        user_request="x",
        target_filename="foo.html",
        existing_code="<html></html>",
        tester_feedback="",
        state=state,
    )
    assert "MUST AVOID" in prompt
    assert "Solve button" in prompt


def test_dislike_reasons_contribute_to_avoid_block(tmp_cwd):
    """Per design: disliked versions' reasons feed the must-avoid
    signal. Without a reason, the bare version label still appears.
    """
    coder = _make_coder()
    out = tmp_cwd / "out" / "foo"
    (out / "v2").mkdir(parents=True)
    (out / "v2" / "foo.html").write_text("<html></html>")
    from src.skills.likes import save_dislike
    save_dislike("foo", 2, reason="ugly Solve button")

    state = {"task_slug": "foo", "sub_project": None}
    prompt = coder._build_incremental_prompt(
        user_request="x",
        target_filename="foo.html",
        existing_code="<html></html>",
        tester_feedback="",
        state=state,
    )
    assert "DISLIKED PRIOR VERSIONS" in prompt
    assert "v2" in prompt
    assert "ugly Solve button" in prompt


def test_missing_slug_skips_injection(tmp_cwd):
    coder = _make_coder()
    from src.skills.likes import add_preference
    add_preference("foo", "dark theme", kind="preserve")
    # No task_slug → no lookup, no block, even when sidecar exists.
    prompt = coder._build_incremental_prompt(
        user_request="x",
        target_filename="foo.html",
        existing_code="<html></html>",
        tester_feedback="",
        state={"task_slug": None},
    )
    assert "USER PREFERENCES" not in prompt
