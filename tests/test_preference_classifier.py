"""Tests for the preference classifier + apply_signal (design §2.7).

The classifier wraps a cheap LLM call; tests mock the LLM response
with ``MagicMock`` so they stay fast + deterministic.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.skills.preference_classifier import (
    PreferenceSignal,
    _parse_classifier_output,
    apply_signal,
    classify_preference,
)


def _mock_llm(reply_content: str):
    llm = MagicMock()
    llm.invoke = MagicMock(
        return_value=MagicMock(content=reply_content))
    return llm


@pytest.fixture
def out_root(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    return root


def _mk_version(out_root: Path, slug: str, version: int) -> None:
    vdir = out_root / slug / f"v{version}"
    vdir.mkdir(parents=True)
    (vdir / f"{slug}.html").write_text("<html></html>")


# --- parser ---

def test_parse_clean_json():
    raw = '{"class":"version_pin","version":1,"feature":null,"confidence":0.9}'
    parsed = _parse_classifier_output(raw)
    assert parsed["class"] == "version_pin"
    assert parsed["version"] == 1


def test_parse_extracts_from_code_fence():
    raw = "```json\n{\"class\":\"none\",\"version\":null,\"feature\":null,\"confidence\":0.95}\n```"
    parsed = _parse_classifier_output(raw)
    assert parsed is not None
    assert parsed["class"] == "none"


def test_parse_returns_none_for_garbage():
    assert _parse_classifier_output("nothing here") is None
    assert _parse_classifier_output("") is None


# --- classifier ---

def test_classifier_returns_signal_on_version_pin():
    llm = _mock_llm(
        '{"class":"version_pin","version":1,"feature":null,"confidence":0.92}')
    sig = classify_preference(llm, "v1 was better")
    assert sig is not None
    assert sig.kind == "version_pin"
    assert sig.version == 1


def test_classifier_respects_confidence_threshold():
    """A classifier output below the threshold should not produce a
    signal — avoids auto-applying misread utterances.
    """
    llm = _mock_llm(
        '{"class":"version_pin","version":3,"feature":null,"confidence":0.4}')
    sig = classify_preference(llm, "something vague", confidence_threshold=0.6)
    assert sig is None


def test_classifier_skips_none_class():
    llm = _mock_llm(
        '{"class":"none","version":null,"feature":null,"confidence":0.99}')
    assert classify_preference(llm, "what time is it?") is None


def test_prefilter_skips_plain_chat():
    """The regex prefilter keeps the classifier from running on plain
    chat turns. No LLM call should happen when no preference keywords
    are present.
    """
    llm = MagicMock()
    llm.invoke = MagicMock()
    assert classify_preference(llm, "what time is it?") is None
    assert classify_preference(llm, "hello there") is None
    assert classify_preference(llm, "can you show me the tests?") is None
    llm.invoke.assert_not_called()


def test_prefilter_lets_preference_keywords_through():
    """Messages with preference markers DO reach the LLM."""
    llm = _mock_llm(
        '{"class":"version_pin","version":1,"feature":null,"confidence":0.95}')
    for message in ["v1 was better", "keep the dark theme",
                    "I hated v3", "get rid of the Solve button",
                    "revert to the previous version"]:
        llm.invoke.reset_mock()
        classify_preference(llm, message)
        assert llm.invoke.called, f"prefilter blocked: {message!r}"


def test_classifier_survives_llm_exception():
    llm = MagicMock()
    llm.invoke = MagicMock(side_effect=RuntimeError("boom"))
    assert classify_preference(llm, "v1 was better") is None


def test_classifier_skips_tiny_messages():
    llm = _mock_llm('{"class":"version_pin","version":1}')
    assert classify_preference(llm, "x") is None


def test_classifier_skips_unparseable_reply():
    llm = _mock_llm("I think version 1 was better")
    assert classify_preference(llm, "v1 was better") is None


# --- apply_signal (with real sidecars) ---

def test_apply_version_pin_writes_like(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    out_root.mkdir()
    _mk_version(out_root, "foo", 1)
    sig = PreferenceSignal(kind="version_pin", version=1, feature=None,
                           confidence=0.9, raw_message="v1 was better")
    result = apply_signal(sig, "foo", out_root=str(out_root))
    assert result["action"] == "like"
    from src.skills.likes import load_like
    assert load_like("foo", out_root=str(out_root)).base_version == "v1"


def test_apply_negative_with_version_writes_dislike(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    out_root.mkdir()
    _mk_version(out_root, "foo", 3)
    sig = PreferenceSignal(kind="negative", version=3, feature=None,
                           confidence=0.9, raw_message="v3 was awful")
    result = apply_signal(sig, "foo", out_root=str(out_root))
    assert result["action"] == "dislike"
    from src.skills.likes import load_reactions
    r = load_reactions("foo", out_root=str(out_root))
    assert r.disliked_versions() == ["v3"]


def test_apply_negative_with_feature_appends_avoid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    out_root.mkdir()
    sig = PreferenceSignal(kind="negative", version=None,
                           feature="Solve button", confidence=0.9,
                           raw_message="get rid of the Solve button")
    result = apply_signal(sig, "foo", out_root=str(out_root))
    assert result["action"] == "avoid"
    from src.skills.likes import load_preferences
    prefs = load_preferences("foo", out_root=str(out_root))
    assert "Solve button" in prefs.must_avoid


def test_apply_feature_preference_appends_preserve(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out_root = tmp_path / "out"
    out_root.mkdir()
    sig = PreferenceSignal(kind="feature_preference", version=None,
                           feature="dark theme", confidence=0.85,
                           raw_message="keep the dark theme")
    result = apply_signal(sig, "foo", out_root=str(out_root))
    assert result["action"] == "preserve"
    from src.skills.likes import load_preferences
    prefs = load_preferences("foo", out_root=str(out_root))
    assert "dark theme" in prefs.must_preserve


def test_apply_with_no_slug_is_noop():
    sig = PreferenceSignal(kind="version_pin", version=1, feature=None,
                           confidence=0.9, raw_message="v1")
    assert apply_signal(sig, slug=None) is None


def test_apply_none_signal_is_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert apply_signal(None, "foo") is None
