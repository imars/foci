"""Tests for per-version likes and project preferences.

Covers the M1 helpers in ``src/skills/likes.py`` — load/save/remove
likes, preference add/remove with stale-contradiction handling, base-
version resolution, and the anti-slug-spawn cluster lookup.
"""
import json
import time
from pathlib import Path

import pytest

from src.skills import likes
from src.skills.likes import (
    ACTIVE_LIKE_WINDOW_SECONDS,
    DISLIKE,
    LIKE,
    Like,
    Reactions,
    _cluster_id,
    _significant_tokens,
    _slugs_same_cluster,
    add_preference,
    clear_reaction,
    find_cluster_like,
    load_like,
    load_preferences,
    load_reactions,
    remove_like,
    remove_preference,
    resolve_base_version,
    save_dislike,
    save_like,
    set_reaction,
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


def test_save_and_load_roundtrip(out_root):
    _mk_version(out_root, "equation-solver", 1)
    like = save_like("equation-solver", 1, reason="v1 was better",
                     out_root=str(out_root))
    assert like.base_version == "v1"
    assert like.slug == "equation-solver"
    loaded = load_like("equation-solver", out_root=str(out_root))
    assert loaded is not None
    assert loaded.base_version == "v1"
    assert loaded.reason == "v1 was better"
    # Cluster id is now a canonical sorted-token-join. `equation-solver`
    # → tokens {equation, solver} → id `equation|solver`.
    assert loaded.project_cluster_id == "equation|solver"


def test_load_returns_none_when_no_sidecar(out_root):
    _mk_version(out_root, "foo", 1)
    assert load_like("foo", out_root=str(out_root)) is None


def test_save_overwrites_prior_pin(out_root):
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 3)
    save_like("foo", 1, out_root=str(out_root))
    save_like("foo", 3, out_root=str(out_root))
    loaded = load_like("foo", out_root=str(out_root))
    assert loaded.base_version == "v3"


def test_load_invalidates_when_version_missing(out_root):
    _mk_version(out_root, "foo", 1)
    save_like("foo", 1, out_root=str(out_root))
    # Delete the pinned version directory.
    vdir = out_root / "foo" / "v1"
    (vdir / "foo.html").unlink()
    vdir.rmdir()
    # load_like should treat the pin as invalid and delete the sidecar.
    assert load_like("foo", out_root=str(out_root)) is None
    assert not (out_root / "foo" / ".likes.json").exists()


def test_remove_like_idempotent(out_root):
    _mk_version(out_root, "foo", 1)
    save_like("foo", 1, out_root=str(out_root))
    assert remove_like("foo", out_root=str(out_root)) is True
    assert remove_like("foo", out_root=str(out_root)) is False
    assert load_like("foo", out_root=str(out_root)) is None


def test_resolve_base_version_no_pin_returns_default(out_root):
    version, like = resolve_base_version("foo", None, 5,
                                         out_root=str(out_root))
    assert version == 5
    assert like is None


def test_resolve_base_version_pin_overrides_default(out_root):
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 5)
    save_like("foo", 1, out_root=str(out_root))
    version, like = resolve_base_version("foo", None, 5,
                                         out_root=str(out_root))
    assert version == 1
    assert like is not None
    assert like.base_version == "v1"


def test_sub_project_isolated(out_root):
    _mk_version(out_root, "app", 2, sub="display-tex")
    _mk_version(out_root, "app", 3)
    save_like("app", 2, sub_project="display-tex",
              out_root=str(out_root))
    # Top-level project has no pin; sub has one.
    assert load_like("app", out_root=str(out_root)) is None
    sub_like = load_like("app", sub_project="display-tex",
                         out_root=str(out_root))
    assert sub_like is not None
    assert sub_like.base_version == "v2"


# --- project cluster / anti-slug-spawn ---

@pytest.mark.parametrize("slug,expected", [
    # Canonical sorted-token-join form; stopwords dropped.
    ("rubiks-cube-demo", "cube|rubiks"),     # "demo" is a stopword
    ("rubiks-cube-sim", "cube|rubiks|sim"),
    ("rubiks", "rubiks"),
    ("equation-solver", "equation|solver"),
    ("fix-mathjax-preview", "mathjax|preview"),  # "fix" is a stopword
    ("foo", "foo"),
    ("", ""),
])
def test_cluster_id_canonical_sorted_tokens(slug, expected):
    assert _cluster_id(slug) == expected


@pytest.mark.parametrize("slug,expected", [
    ("rubiks-cube-demo", frozenset({"rubiks", "cube"})),
    ("fix-mathjax-preview", frozenset({"mathjax", "preview"})),
    ("update-the-html", frozenset()),  # all stopwords
    ("build-simple-test", frozenset()),
    ("", frozenset()),
])
def test_significant_tokens_drops_stopwords(slug, expected):
    assert _significant_tokens(slug) == expected


@pytest.mark.parametrize("a,b,expected", [
    # Prefix-style siblings: still same cluster (token overlap on `rubiks` + `cube`).
    ("rubiks-cube-demo", "rubiks-cube-sim", True),
    # conv6 acceptance-test case: verb-prefixed fix slug shares `mathjax`.
    ("fix-mathjax-preview", "mathjax-editor", True),
    # Different projects entirely, no token overlap.
    ("pomodoro-timer", "mathjax-editor", False),
    # Same slug → trivially same cluster.
    ("equation-solver", "equation-solver", True),
    # Overlap is ONLY on stopwords — not a cluster.
    ("fix-the-build", "add-a-test", False),
    # One side has no significant tokens → can't cluster.
    ("html-template", "pomodoro-timer", False),
    # Empty slug → no cluster.
    ("", "foo", False),
])
def test_slugs_same_cluster_token_overlap(a, b, expected):
    assert _slugs_same_cluster(a, b) is expected


def test_find_cluster_like_returns_fresh_sibling(out_root):
    _mk_version(out_root, "rubiks-cube-demo", 3)
    _mk_version(out_root, "rubiks-cube-sim", 5)
    save_like("rubiks-cube-demo", 3, out_root=str(out_root))
    # Looking from sim's perspective, demo's fresh like should surface
    # (shared tokens: rubiks, cube).
    found = find_cluster_like("rubiks-cube-sim", out_root=str(out_root))
    assert found is not None
    assert found.slug == "rubiks-cube-demo"
    assert found.base_version == "v3"


def test_find_cluster_like_catches_verb_prefix_drift(out_root):
    """Conv6 acceptance-test regression: when the slug picker emits
    ``fix-<topic>-<subject>`` for a follow-up turn, the likes cluster
    lookup must still find the original ``<topic>-…`` project via
    token overlap. The previous prefix heuristic required the first
    hyphen-delimited token to match and would have missed this case.
    """
    _mk_version(out_root, "mathjax-editor", 1)
    save_like("mathjax-editor", 1, out_root=str(out_root))
    found = find_cluster_like("fix-mathjax-preview",
                              out_root=str(out_root))
    assert found is not None
    assert found.slug == "mathjax-editor"
    assert found.base_version == "v1"


def test_find_cluster_like_skips_self(out_root):
    """A slug with a fresh like on itself is not its own cluster
    *sibling* — the cluster lookup exists for redirect-to-other-slug
    cases. Self-pins are handled by ``load_like`` in PA_Runtime.
    """
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3, out_root=str(out_root))
    # Looking from the same slug's perspective → no sibling exists.
    assert find_cluster_like("rubiks-cube-demo",
                             out_root=str(out_root)) is None


def test_find_cluster_like_rejects_all_stopword_slug(out_root):
    """If the query slug reduces to an empty significant-token set
    (``the-html-template`` → all stopwords), refuse to cluster at
    all. Accepting such queries would match essentially every project
    and trigger unwanted redirects.
    """
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3, out_root=str(out_root))
    assert find_cluster_like("the-html-template",
                             out_root=str(out_root)) is None


def test_find_cluster_like_ignores_stale(out_root):
    _mk_version(out_root, "rubiks-cube-demo", 3)
    save_like("rubiks-cube-demo", 3, out_root=str(out_root))
    # Backdate the reaction past the freshness window.
    path = out_root / "rubiks-cube-demo" / ".likes.json"
    data = json.loads(path.read_text())
    # New schema: reactions is a dict of version → {kind, at, reason}.
    for v in data.get("reactions", {}).values():
        v["at"] = time.time() - ACTIVE_LIKE_WINDOW_SECONDS - 10
    path.write_text(json.dumps(data))
    assert find_cluster_like("rubiks-cube-sim",
                             out_root=str(out_root)) is None


def test_find_cluster_like_ignores_other_cluster(out_root):
    _mk_version(out_root, "equation-solver", 1)
    save_like("equation-solver", 1, out_root=str(out_root))
    # A rubiks query should not see an equation-solver like.
    assert find_cluster_like("rubiks-cube-demo",
                             out_root=str(out_root)) is None


# --- preferences ---

def test_preferences_empty_by_default(out_root):
    prefs = load_preferences("foo", out_root=str(out_root))
    assert prefs.must_preserve == []
    assert prefs.must_avoid == []


def test_add_preference_preserves(out_root):
    prefs = add_preference("foo", "dark theme", kind="preserve",
                           out_root=str(out_root))
    assert "dark theme" in prefs.must_preserve
    prefs2 = load_preferences("foo", out_root=str(out_root))
    assert "dark theme" in prefs2.must_preserve


def test_add_preference_avoid(out_root):
    prefs = add_preference("foo", "Solve button", kind="avoid",
                           out_root=str(out_root))
    assert "Solve button" in prefs.must_avoid


def test_add_preference_contradiction_moves_entry(out_root):
    add_preference("foo", "dark theme", kind="preserve",
                   out_root=str(out_root))
    # User changes their mind: now avoid.
    prefs = add_preference("foo", "dark theme", kind="avoid",
                           out_root=str(out_root))
    assert "dark theme" in prefs.must_avoid
    assert "dark theme" not in prefs.must_preserve


def test_add_preference_dedupes(out_root):
    add_preference("foo", "dark theme", kind="preserve",
                   out_root=str(out_root))
    prefs = add_preference("foo", "dark theme", kind="preserve",
                           out_root=str(out_root))
    assert prefs.must_preserve.count("dark theme") == 1


def test_remove_preference(out_root):
    add_preference("foo", "dark theme", kind="preserve",
                   out_root=str(out_root))
    prefs = remove_preference("foo", "dark theme",
                              out_root=str(out_root))
    assert "dark theme" not in prefs.must_preserve


def test_invalid_kind_rejected(out_root):
    with pytest.raises(ValueError):
        add_preference("foo", "x", kind="whatever",
                       out_root=str(out_root))


# --- dislikes ---

def test_save_dislike_records_reaction(out_root):
    _mk_version(out_root, "foo", 2)
    save_dislike("foo", 2, reason="ugly button", out_root=str(out_root))
    reactions = load_reactions("foo", out_root=str(out_root))
    assert reactions.disliked_versions() == ["v2"]
    assert reactions.by_version["v2"].reason == "ugly button"


def test_dislike_and_like_coexist_on_different_versions(out_root):
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 2)
    save_like("foo", 1, out_root=str(out_root))
    save_dislike("foo", 2, out_root=str(out_root))
    r = load_reactions("foo", out_root=str(out_root))
    assert r.liked_version() == "v1"
    assert r.disliked_versions() == ["v2"]


def test_setting_like_clears_other_like(out_root):
    """Single-like invariant: pinning v3 while v1 is pinned moves the
    pin rather than creating a second one.
    """
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 3)
    save_like("foo", 1, out_root=str(out_root))
    save_like("foo", 3, out_root=str(out_root))
    r = load_reactions("foo", out_root=str(out_root))
    assert r.liked_version() == "v3"
    assert len([v for v, rx in r.by_version.items()
                if rx.kind == LIKE]) == 1


def test_setting_dislike_on_liked_version_replaces_like(out_root):
    """A version's reaction is single-slot. Setting dislike on v1
    while v1 was liked replaces the reaction; v1 is now disliked
    AND has no pin anymore.
    """
    _mk_version(out_root, "foo", 1)
    save_like("foo", 1, out_root=str(out_root))
    save_dislike("foo", 1, out_root=str(out_root))
    r = load_reactions("foo", out_root=str(out_root))
    assert r.liked_version() is None
    assert r.disliked_versions() == ["v1"]


def test_multiple_dislikes_allowed(out_root):
    for n in (2, 4, 5):
        _mk_version(out_root, "foo", n)
        save_dislike("foo", n, out_root=str(out_root))
    r = load_reactions("foo", out_root=str(out_root))
    assert sorted(r.disliked_versions()) == ["v2", "v4", "v5"]


def test_clear_reaction_removes_entry(out_root):
    _mk_version(out_root, "foo", 2)
    save_dislike("foo", 2, out_root=str(out_root))
    assert clear_reaction("foo", 2, out_root=str(out_root)) is True
    r = load_reactions("foo", out_root=str(out_root))
    assert r.disliked_versions() == []
    # Sidecar removed when empty.
    assert not (out_root / "foo" / ".likes.json").exists()


def test_clear_reaction_idempotent(out_root):
    assert clear_reaction("foo", 2, out_root=str(out_root)) is False


def test_resolve_base_version_steps_past_disliked_latest(out_root):
    """If v_latest is disliked and no like exists, resolution steps
    down to the most-recent non-disliked version.
    """
    for n in (1, 2, 3):
        _mk_version(out_root, "foo", n)
    save_dislike("foo", 3, out_root=str(out_root))
    version, like = resolve_base_version("foo", None, 3,
                                         out_root=str(out_root))
    assert version == 2
    assert like is None


def test_resolve_base_version_steps_past_consecutive_dislikes(out_root):
    for n in (1, 2, 3, 4):
        _mk_version(out_root, "foo", n)
    save_dislike("foo", 3, out_root=str(out_root))
    save_dislike("foo", 4, out_root=str(out_root))
    version, _ = resolve_base_version("foo", None, 4,
                                      out_root=str(out_root))
    assert version == 2


def test_resolve_base_version_like_beats_dislike(out_root):
    """If a version is liked and some other version is disliked, the
    liked version is still the base.
    """
    for n in (1, 2, 3):
        _mk_version(out_root, "foo", n)
    save_like("foo", 2, out_root=str(out_root))
    save_dislike("foo", 3, out_root=str(out_root))
    version, like = resolve_base_version("foo", None, 3,
                                         out_root=str(out_root))
    assert version == 2
    assert like is not None
    assert like.base_version == "v2"


def test_set_reaction_bad_kind_raises(out_root):
    _mk_version(out_root, "foo", 1)
    with pytest.raises(ValueError):
        set_reaction("foo", 1, "meh", out_root=str(out_root))


# --- v1 schema backcompat ---

def test_load_reactions_reads_v1_base_version(out_root, tmp_path):
    """Existing .likes.json files in the old shape must still load."""
    _mk_version(out_root, "foo", 1)
    path = out_root / "foo" / ".likes.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "slug": "foo",
        "base_version": "v1",
        "liked_at": time.time(),
    }))
    r = load_reactions("foo", out_root=str(out_root))
    assert r.liked_version() == "v1"


# --- is_active freshness ---

def test_like_is_active_within_window():
    like = Like(schema_version=1, slug="foo", base_version="v1",
                liked_at=time.time() - 60)
    assert like.is_active() is True


def test_like_is_active_rejects_stale():
    like = Like(schema_version=1, slug="foo", base_version="v1",
                liked_at=time.time() - ACTIVE_LIKE_WINDOW_SECONDS - 10)
    assert like.is_active() is False
