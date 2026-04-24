"""REST endpoint tests for /api/projects/{slug}/likes and /preferences.

Direct async-function invocation (no TestClient) to skip PARuntime
init, following the pattern in ``test_scheduler_endpoints.py``.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException


@pytest.fixture
def out_root(tmp_path, monkeypatch):
    root = tmp_path / "out"
    root.mkdir()
    monkeypatch.setattr("src.api.server.OUT_DIR", root)
    return root


def _mk_version(out_root: Path, slug: str, version: int,
                sub: str | None = None) -> Path:
    parts = [slug]
    if sub:
        parts.append(sub)
    parts.append(f"v{version}")
    vdir = out_root.joinpath(*parts)
    vdir.mkdir(parents=True)
    (vdir / f"{slug}.html").write_text("<html></html>")
    return vdir


def _run(coro):
    return asyncio.run(coro)


# --- pin / unpin / get ---

def test_pin_creates_likes_sidecar(out_root):
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "equation-solver", 1)
    result = _run(pin_like("equation-solver", 1))
    assert result["status"] == "pinned"
    assert result["like"]["base_version"] == "v1"
    assert (out_root / "equation-solver" / ".likes.json").is_file()
    # GET should return the same pin.
    got = _run(get_likes("equation-solver"))
    assert got["base_version"] == "v1"


def test_pin_missing_version_404(out_root):
    from src.api.server import pin_like
    with pytest.raises(HTTPException) as exc:
        _run(pin_like("ghost", 3))
    assert exc.value.status_code == 404


def test_pin_invalid_slug_400(out_root):
    from src.api.server import pin_like
    with pytest.raises(HTTPException) as exc:
        _run(pin_like("Bad Slug!", 1))
    assert exc.value.status_code == 400


def test_pin_invalid_version_400(out_root):
    from src.api.server import pin_like
    with pytest.raises(HTTPException) as exc:
        _run(pin_like("foo", 0))
    assert exc.value.status_code == 400


def test_pin_moves_between_versions(out_root):
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 3)
    _run(pin_like("foo", 1))
    _run(pin_like("foo", 3))
    got = _run(get_likes("foo"))
    assert got["base_version"] == "v3"


def test_unpin_removes_sidecar(out_root):
    from src.api.server import pin_like, unpin_like
    _mk_version(out_root, "foo", 1)
    _run(pin_like("foo", 1))
    result = _run(unpin_like("foo", 1))
    assert result["status"] == "unpinned"
    assert not (out_root / "foo" / ".likes.json").exists()


def test_unpin_when_no_pin_is_noop(out_root):
    from src.api.server import unpin_like
    result = _run(unpin_like("foo", 1))
    assert result["status"] == "noop"


def test_unpin_wrong_version_409(out_root):
    from src.api.server import pin_like, unpin_like
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 3)
    _run(pin_like("foo", 3))
    with pytest.raises(HTTPException) as exc:
        _run(unpin_like("foo", 1))
    assert exc.value.status_code == 409


def test_get_likes_404_when_unpinned(out_root):
    from src.api.server import get_likes
    with pytest.raises(HTTPException) as exc:
        _run(get_likes("foo"))
    assert exc.value.status_code == 404


def test_pin_with_reason_body(out_root):
    """Long-press memo: POST body ``{"reason": "…"}`` persists on the
    reaction entry and surfaces in subsequent GETs.
    """
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "foo", 1)
    _run(pin_like("foo", 1, body={"reason": "v1 was the cleanest design"}))
    got = _run(get_likes("foo"))
    assert got["reason"] == "v1 was the cleanest design"


def test_pin_dislike_with_reason_body(out_root):
    from src.api.server import pin_dislike, get_reactions
    _mk_version(out_root, "foo", 2)
    _run(pin_dislike("foo", 2,
                     body={"reason": "Solve button looks ugly"}))
    reactions = _run(get_reactions("foo"))
    assert reactions["reactions"]["v2"]["reason"] == "Solve button looks ugly"


def test_reason_empty_string_normalised_to_none(out_root):
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "foo", 1)
    _run(pin_like("foo", 1, body={"reason": "   "}))
    got = _run(get_likes("foo"))
    assert "reason" not in got or got["reason"] is None


def test_reason_length_capped(out_root):
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "foo", 1)
    long_reason = "x" * 1000
    _run(pin_like("foo", 1, body={"reason": long_reason}))
    got = _run(get_likes("foo"))
    assert len(got["reason"]) == 500


def test_sub_project_roundtrip(out_root):
    from src.api.server import pin_like, get_likes
    _mk_version(out_root, "app", 2, sub="display-tex")
    _run(pin_like("app", 2, sub_project="display-tex"))
    got = _run(get_likes("app", sub_project="display-tex"))
    assert got["base_version"] == "v2"
    assert got["sub_project"] == "display-tex"
    # Top-level has no pin.
    with pytest.raises(HTTPException):
        _run(get_likes("app"))


# --- dislike / three-way reactions ---

def test_dislike_creates_reaction(out_root):
    from src.api.server import pin_dislike, get_reactions
    _mk_version(out_root, "foo", 2)
    result = _run(pin_dislike("foo", 2))
    assert result["status"] == "disliked"
    reactions = _run(get_reactions("foo"))
    assert reactions["reactions"]["v2"]["kind"] == "dislike"


def test_reactions_endpoint_empty_by_default(out_root):
    from src.api.server import get_reactions
    reactions = _run(get_reactions("foo"))
    assert reactions["reactions"] == {}


def test_like_then_dislike_same_version_replaces(out_root):
    from src.api.server import pin_like, pin_dislike, get_likes, get_reactions
    _mk_version(out_root, "foo", 1)
    _run(pin_like("foo", 1))
    _run(pin_dislike("foo", 1))
    # Like view is now 404.
    with pytest.raises(HTTPException):
        _run(get_likes("foo"))
    reactions = _run(get_reactions("foo"))
    assert reactions["reactions"]["v1"]["kind"] == "dislike"


def test_clear_reaction_removes_either_kind(out_root):
    from src.api.server import pin_like, clear_version_reaction, get_reactions
    _mk_version(out_root, "foo", 1)
    _run(pin_like("foo", 1))
    result = _run(clear_version_reaction("foo", 1))
    assert result["status"] == "cleared"
    # Second call is a noop.
    result2 = _run(clear_version_reaction("foo", 1))
    assert result2["status"] == "noop"
    reactions = _run(get_reactions("foo"))
    assert reactions["reactions"] == {}


def test_dislike_on_missing_version_404(out_root):
    from src.api.server import pin_dislike
    with pytest.raises(HTTPException) as exc:
        _run(pin_dislike("ghost", 1))
    assert exc.value.status_code == 404


# --- preferences endpoint ---

def test_preferences_empty_by_default(out_root):
    from src.api.server import get_preferences
    prefs = _run(get_preferences("foo"))
    assert prefs["must_preserve"] == []
    assert prefs["must_avoid"] == []


def test_post_preference_preserves(out_root):
    from src.api.server import post_preference, get_preferences
    prefs = _run(post_preference("foo", {"entry": "dark theme",
                                          "kind": "preserve"}))
    assert "dark theme" in prefs["must_preserve"]
    assert prefs["must_avoid"] == []
    # Reload via GET.
    got = _run(get_preferences("foo"))
    assert got["must_preserve"] == ["dark theme"]


def test_post_preference_avoid(out_root):
    from src.api.server import post_preference
    prefs = _run(post_preference("foo", {"entry": "Solve button",
                                          "kind": "avoid"}))
    assert "Solve button" in prefs["must_avoid"]


def test_post_preference_contradiction_moves(out_root):
    from src.api.server import post_preference
    _run(post_preference("foo", {"entry": "dark theme",
                                  "kind": "preserve"}))
    prefs = _run(post_preference("foo", {"entry": "dark theme",
                                          "kind": "avoid"}))
    assert "dark theme" in prefs["must_avoid"]
    assert "dark theme" not in prefs["must_preserve"]


def test_post_preference_missing_entry_400(out_root):
    from src.api.server import post_preference
    with pytest.raises(HTTPException) as exc:
        _run(post_preference("foo", {}))
    assert exc.value.status_code == 400


def test_post_preference_bad_kind_400(out_root):
    from src.api.server import post_preference
    with pytest.raises(HTTPException) as exc:
        _run(post_preference("foo", {"entry": "x", "kind": "zzz"}))
    assert exc.value.status_code == 400


def test_delete_preference(out_root):
    from src.api.server import post_preference, delete_preference
    _run(post_preference("foo", {"entry": "dark theme",
                                  "kind": "preserve"}))
    prefs = _run(delete_preference("foo", entry="dark theme"))
    assert "dark theme" not in prefs["must_preserve"]
