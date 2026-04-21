"""Tests for the cross-slug ``likes_index.json`` (design §2.8).

Covers: roundtrip (save → index upsert, clear → index removal),
description-based lookup across slug history (the Rubik's case),
deep-history recall where the older slug shares no prefix with the
active one, stopword-only refusal, and concurrent-writer consistency
under the file lock.

The index is intentionally rebuildable from per-project sidecars, so
these tests exercise the sidecar → index pipeline end-to-end rather
than poking the index file directly where a public helper exists.
"""
from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest

from src.skills import likes
from src.skills.likes import (
    LIKES_INDEX_FILENAME,
    LIKES_INDEX_SCHEMA_VERSION,
    clear_reaction,
    find_like_by_description,
    load_likes_index,
    save_dislike,
    save_like,
    update_likes_index,
    load_reactions,
)


@pytest.fixture
def out_root(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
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


def _index_entries(out_root: Path) -> list[dict]:
    return load_likes_index(str(out_root))["entries"]


# --- roundtrip ------------------------------------------------------

def test_save_like_upserts_index(out_root):
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3,
              prompt="build me a rubik's cube simulator with three.js",
              out_root=str(out_root))

    index_path = out_root / LIKES_INDEX_FILENAME
    assert index_path.is_file()
    data = json.loads(index_path.read_text())
    assert data["schema_version"] == LIKES_INDEX_SCHEMA_VERSION
    assert len(data["entries"]) == 1
    entry = data["entries"][0]
    assert entry["slug"] == "rubiks-cube-demo"
    assert entry["sub_project"] is None
    assert entry["liked_versions"] == ["v3"]
    assert entry["disliked_versions"] == []
    assert "rubiks" in entry["keywords"]
    assert "cube" in entry["keywords"]
    # Prompt tokens enrich the keyword set — "simulator" is not in the
    # slug but should be in keywords via the last-seen-prompt path.
    assert "simulator" in entry["keywords"]
    assert entry["last_seen_prompt"].startswith("build me a rubik")


def test_save_dislike_only_still_indexed(out_root):
    """An entry with only dislikes and no like is tracked but not
    returned from description lookups (it's not a pin target)."""
    _mk_version(out_root, "equation-solver", 1)
    save_dislike("equation-solver", 1, out_root=str(out_root))

    entries = _index_entries(out_root)
    assert len(entries) == 1
    assert entries[0]["liked_versions"] == []
    assert entries[0]["disliked_versions"] == ["v1"]

    # Description lookup must skip entries without a live like.
    assert find_like_by_description("equation solver",
                                    out_root=str(out_root)) is None


def test_clear_reaction_drops_index_row(out_root):
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3, out_root=str(out_root))
    assert len(_index_entries(out_root)) == 1

    clear_reaction("rubiks-cube-demo", 3, out_root=str(out_root))

    # With no reactions left the row is removed entirely — the index
    # is a positive list, not a tombstone log.
    assert _index_entries(out_root) == []


def test_move_like_updates_versions(out_root):
    _mk_version(out_root, "rubiks-cube-demo", 3)
    _mk_version(out_root, "rubiks-cube-demo", 4)
    save_like("rubiks-cube-demo", 3,
              prompt="rubiks cube simulator", out_root=str(out_root))
    save_like("rubiks-cube-demo", 4, out_root=str(out_root))

    entries = _index_entries(out_root)
    assert len(entries) == 1
    assert entries[0]["liked_versions"] == ["v4"]
    # Keywords/prompt preserved when no new prompt is supplied on the
    # second save — the earlier context shouldn't evaporate.
    assert entries[0]["last_seen_prompt"] == "rubiks cube simulator"


# --- description-based lookup (Rubik's case) ------------------------

def test_find_by_description_resolves_rubiks_among_clutter(out_root):
    """The canonical §1.1 case: multiple likes-bearing siblings plus
    noise slugs; a natural-language description finds the right one."""
    for slug, version in [
        ("rubiks-cube-demo", 3),
        ("todo-list-app", 2),
        ("portfolio-site", 1),
        ("recipe-browser", 1),
    ]:
        _mk_version(out_root, slug, version)
    # Only the rubik's slug has a like — the others are noise projects
    # that exist on disk but never had a pin.
    save_like("rubiks-cube-demo", 3,
              prompt="three.js rubiks cube simulator with mouse rotation",
              out_root=str(out_root))

    like = find_like_by_description("rubiks cube simulator",
                                    out_root=str(out_root))
    assert like is not None
    assert like.slug == "rubiks-cube-demo"
    assert like.base_version == "v3"


def test_find_by_description_deep_history(out_root):
    """Three unrelated projects, a recent pin on one, a description
    query against the oldest pin. The oldest still wins on keyword
    overlap because the query tokens match its stored keywords, not
    the recent ones'. Recency is a tiebreaker, not a ranker."""
    import time as _time
    # Oldest liked project — this is the target.
    _mk_version(out_root, "abacus-calc", 1)
    save_like("abacus-calc", 1,
              prompt="abacus arithmetic calculator widget",
              out_root=str(out_root))
    # Rewind its liked_at so it's older than the next two.
    r = load_reactions("abacus-calc", out_root=str(out_root))
    for rx in r.by_version.values():
        rx.at -= 7 * 24 * 3600  # a week ago
    likes._save_reactions(r, str(out_root))
    # Refresh the index with the backdated timestamp.
    update_likes_index("abacus-calc", None, r, out_root=str(out_root))

    _time.sleep(0.01)
    _mk_version(out_root, "flashcards", 2)
    save_like("flashcards", 2,
              prompt="flashcards spaced repetition learning app",
              out_root=str(out_root))
    _mk_version(out_root, "weather-dash", 1)
    save_like("weather-dash", 1,
              prompt="weather dashboard with forecast",
              out_root=str(out_root))

    like = find_like_by_description(
        "that abacus calculator I built a while back",
        out_root=str(out_root))
    assert like is not None
    assert like.slug == "abacus-calc"


def test_find_by_description_stopwords_only_returns_none(out_root):
    """A description that tokenises to nothing discriminating must not
    pick a random pin — better to miss than to redirect blindly."""
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3,
              prompt="rubiks cube simulator", out_root=str(out_root))

    # All tokens here are stopwords per _CLUSTER_STOPWORDS
    # ("the", "app", "demo", "make", "simple", "new", "basic", "project").
    assert find_like_by_description("make the app",
                                    out_root=str(out_root)) is None
    assert find_like_by_description("a new basic demo project",
                                    out_root=str(out_root)) is None
    assert find_like_by_description("", out_root=str(out_root)) is None


def test_find_by_description_min_overlap_gate(out_root):
    """With ``min_overlap=2`` (the PA_Runtime setting), a single shared
    token is too thin a signal to redirect. Two shared tokens pass."""
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3,
              prompt="rubiks cube simulator three.js",
              out_root=str(out_root))

    # One shared token ("cube") — should fail the ≥2 gate.
    assert find_like_by_description(
        "ice cube tray",
        out_root=str(out_root), min_overlap=2) is None
    # Two shared tokens — passes.
    assert find_like_by_description(
        "rubiks cube",
        out_root=str(out_root), min_overlap=2) is not None


def test_find_by_description_skips_stale_sidecar(out_root):
    """If the sidecar has been unpinned but the index row survives,
    the lookup silently skips the stale row rather than returning a
    Like that no longer corresponds to a real pin. The index heals
    on the next mutation."""
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3,
              prompt="rubiks cube simulator", out_root=str(out_root))

    # Simulate drift: unpin by hand by removing the sidecar, leaving
    # the index row behind. A user manually editing out/ would be one
    # path to this state.
    (out_root / "rubiks-cube-demo" / ".likes.json").unlink()

    assert find_like_by_description("rubiks cube simulator",
                                    out_root=str(out_root)) is None


# --- concurrency ----------------------------------------------------

def test_concurrent_save_like_consistent_index(out_root):
    """Twenty writers across twenty distinct slugs must produce a
    well-formed index with exactly one row per slug. The shared
    resource being tested is the index (not the per-slug sidecars,
    which are serialised by virtue of each thread owning its own
    slug); without the index file lock the last-write-wins
    read-modify-write races silently drop entries."""
    slugs = [f"slug-{i}-kw{i}" for i in range(20)]
    for slug in slugs:
        _mk_version(out_root, slug, 1)

    barrier = threading.Barrier(len(slugs))
    errors: list[BaseException] = []

    def _writer(slug: str):
        try:
            barrier.wait(timeout=5.0)
            save_like(slug, 1, prompt=f"a {slug} project",
                      out_root=str(out_root))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(s,)) for s in slugs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, f"writer errors: {errors}"
    data = load_likes_index(str(out_root))
    assert data["schema_version"] == LIKES_INDEX_SCHEMA_VERSION
    rows_by_slug = {e["slug"]: e for e in data["entries"]}
    assert set(rows_by_slug) == set(slugs), (
        f"missing or duplicated slugs: {set(rows_by_slug) ^ set(slugs)}")
    for _, entry in rows_by_slug.items():
        assert entry["liked_versions"] == ["v1"]
        assert entry["disliked_versions"] == []


# --- REST endpoint --------------------------------------------------

def test_endpoint_get_likes_index(out_root, monkeypatch):
    """``GET /api/projects/_index/likes`` exposes the index verbatim."""
    from src.api import server
    monkeypatch.setattr(server, "OUT_DIR", out_root)

    # Empty index before any like.
    empty = asyncio.run(server.get_likes_index())
    assert empty == {"schema_version": LIKES_INDEX_SCHEMA_VERSION,
                     "entries": []}

    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3,
              prompt="rubiks cube simulator", out_root=str(out_root))

    data = asyncio.run(server.get_likes_index())
    assert data["schema_version"] == LIKES_INDEX_SCHEMA_VERSION
    assert len(data["entries"]) == 1
    assert data["entries"][0]["slug"] == "rubiks-cube-demo"
