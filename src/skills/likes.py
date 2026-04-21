"""Per-version reactions — likes and dislikes — plus free-form
``must_preserve`` / ``must_avoid`` preferences.

See ``docs/design/per_version_likes.md`` for the full design.

This module owns two sidecar files per project:

- ``out/<slug>/<sub?>/.likes.json`` — per-version reactions. Each
  version may carry at most one reaction: ``like`` (the base for next
  iteration — at most one per project) or ``dislike`` (explicitly
  rejected — any number). Consumed by ``PA_Runtime`` at base resolution
  so a fix turn edits from the liked version, or falls back past any
  disliked ``v_latest`` to the most-recent non-disliked one.
- ``out/<slug>/<sub?>/.preferences.json`` — free-form feature-level
  ``must_preserve`` / ``must_avoid`` strings. Consumed by the coder
  prompt on iterative turns.

Zero-friction (§2.0): writes are idempotent; reads are a pure function
of the filesystem; no LLM calls. Calls that fail degrade to "no
reaction" rather than raising, so callers can fall through to the
pre-reactions default.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

from src.skills.slug_resolver import project_dir

LIKES_FILENAME = ".likes.json"
PREFERENCES_FILENAME = ".preferences.json"
REACTIONS_SCHEMA_VERSION = 2
PREFERENCES_SCHEMA_VERSION = 1

# Freshness window for cross-slug likes cluster. An "active" like is
# one written within this many seconds — used by the anti-slug-spawn
# check to decide whether a newer cluster sibling should be used
# instead of inventing a new slug.
ACTIVE_LIKE_WINDOW_SECONDS = 3600  # 1 hour

LIKE = "like"
DISLIKE = "dislike"
_VALID_KINDS = (LIKE, DISLIKE)


@dataclass
class Reaction:
    """A single per-version reaction. ``kind`` is ``"like"`` or
    ``"dislike"``. ``at`` is a float wall-clock timestamp. ``reason``
    is an optional human-readable note (from the classifier attribution
    or a UI text field).
    """
    kind: str
    at: float
    reason: Optional[str] = None


@dataclass
class Reactions:
    """All per-version reactions for a single project (slug + sub).

    ``by_version`` maps ``"v1"`` → ``Reaction``. The single-like
    invariant (at most one ``kind == "like"`` across the map) is
    enforced by ``set_reaction``.
    """
    schema_version: int
    slug: str
    sub_project: Optional[str] = None
    by_version: dict[str, Reaction] = field(default_factory=dict)
    project_cluster_id: Optional[str] = None

    def to_json(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "slug": self.slug,
            "sub_project": self.sub_project,
            "project_cluster_id": self.project_cluster_id,
            "reactions": {
                v: asdict(r) for v, r in self.by_version.items()
            },
        }

    def liked_version(self) -> Optional[str]:
        for v, r in self.by_version.items():
            if r.kind == LIKE:
                return v
        return None

    def disliked_versions(self) -> list[str]:
        return [v for v, r in self.by_version.items()
                if r.kind == DISLIKE]

    def like_is_active(self, now: Optional[float] = None) -> bool:
        v = self.liked_version()
        if v is None:
            return False
        if now is None:
            now = time.time()
        return (now - self.by_version[v].at) <= ACTIVE_LIKE_WINDOW_SECONDS


# --- public API -----------------------------------------------------


def _reactions_path(slug: str, sub_project: Optional[str],
                    out_root: str = "out") -> Path:
    return Path(project_dir(slug, sub_project, out_root)) / LIKES_FILENAME


def _prefs_path(slug: str, sub_project: Optional[str],
                out_root: str = "out") -> Path:
    return Path(project_dir(slug, sub_project, out_root)) / PREFERENCES_FILENAME


# Stopwords stripped before token-overlap cluster matching. Mirrors
# the set used in ``runtime_wrapper._determine_iterative_mode`` (which
# decides whether two turns belong to the same project). A slug like
# ``fix-mathjax-preview`` should share a cluster with ``mathjax-editor``
# — the discriminating token is ``mathjax``, not ``fix`` or ``preview``.
# Keeping both sets in sync is intentional: the likes cluster match
# and the iterative-mode gate should agree on what counts as "same
# project", so a user pin mirrors what the pipeline already infers.
_CLUSTER_STOPWORDS = frozenset({
    # Structural filler
    "the", "a", "an",
    # Language / format
    "latex", "html", "python", "web", "app", "js", "javascript",
    "template", "document", "file", "code", "script",
    # Generic/empty qualifiers
    "simple", "basic", "new", "test", "hello", "world",
    # Action-verb prefixes the slug picker leans on when the prompt
    # is a fix request rather than a fresh build — these muddy the
    # cluster boundary if left in.
    "fix", "update", "build", "add", "make", "create",
    # Project-neutral containers
    "project", "demo", "example", "sample",
})


def _significant_tokens(slug: str) -> frozenset[str]:
    """Split a slug into kebab-tokens and strip non-discriminating ones.

    An empty slug or one that consists entirely of stopwords returns
    an empty frozenset; callers treat that as "can't cluster reliably"
    and fall back to exact-slug matching or decline to redirect.
    """
    if not slug:
        return frozenset()
    return frozenset(
        t for t in slug.split("-")
        if t and t not in _CLUSTER_STOPWORDS
    )


def _slugs_same_cluster(slug_a: str, slug_b: str) -> bool:
    """Two slugs share a cluster iff their significant-token sets
    overlap. This is strictly more permissive than the earlier prefix
    heuristic (``rubiks-cube-demo`` ≈ ``rubiks-cube-sim`` via the
    ``rubiks`` prefix) AND catches the conv6 acceptance-test case
    (``fix-mathjax-preview`` ≈ ``mathjax-editor`` via the ``mathjax``
    token) that the prefix check missed.
    """
    if not slug_a or not slug_b or slug_a == slug_b:
        return slug_a == slug_b and bool(slug_a)
    a = _significant_tokens(slug_a)
    b = _significant_tokens(slug_b)
    if not a or not b:
        return False
    return bool(a & b)


def _cluster_id(slug: str) -> str:
    """Return the project-cluster id for a slug.

    Now emits a canonical form derived from the significant-token set
    (sorted, ``|``-joined) so two slugs with overlapping tokens get
    related ids even when the prefix differs. Retained as the sidecar
    field ``project_cluster_id`` for v1→v2 backcompat (old sidecars
    store the prefix form). Cluster membership at query time is
    decided by ``_slugs_same_cluster``, not this id — the id is a
    stable storage breadcrumb, not the matching predicate.
    """
    tokens = _significant_tokens(slug)
    if tokens:
        return "|".join(sorted(tokens))
    # Fallback: all-stopword slug — preserve the old behaviour so
    # sidecars still round-trip without losing a cluster key.
    if not slug:
        return ""
    return slug.split("-", 1)[0] or slug


def _version_str(n: int) -> str:
    return f"v{int(n)}"


def _version_int(v: str) -> Optional[int]:
    if isinstance(v, str) and v.startswith("v") and v[1:].isdigit():
        return int(v[1:])
    return None


def _version_dir_exists(slug: str, sub_project: Optional[str],
                        version_str: str, out_root: str) -> bool:
    from src.skills.slug_resolver import versioned_dir
    n = _version_int(version_str)
    if n is None:
        return False
    return Path(versioned_dir(slug, sub_project, n, out_root)).is_dir()


def load_reactions(slug: str,
                   sub_project: Optional[str] = None,
                   out_root: str = "out") -> Reactions:
    """Return the current ``Reactions`` for a project.

    Always returns a ``Reactions`` instance. Auto-invalidates reactions
    whose target version directory is missing: such entries are dropped
    from the returned map AND the sidecar is rewritten, so a stale pin
    pointing at a deleted version doesn't leak into downstream callers.
    """
    empty = Reactions(
        schema_version=REACTIONS_SCHEMA_VERSION,
        slug=slug,
        sub_project=sub_project,
        by_version={},
        project_cluster_id=_cluster_id(slug),
    )
    path = _reactions_path(slug, sub_project, out_root)
    if not path.is_file():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty

    by_version: dict[str, Reaction] = {}

    # v1 backcompat: old schema had top-level ``base_version`` + ``liked_at``.
    if "base_version" in data and "reactions" not in data:
        bv = data.get("base_version")
        if isinstance(bv, str):
            by_version[bv] = Reaction(
                kind=LIKE,
                at=float(data.get("liked_at", 0.0)),
                reason=data.get("reason"),
            )
    else:
        raw = data.get("reactions") or {}
        if isinstance(raw, dict):
            for v, r in raw.items():
                if not isinstance(r, dict):
                    continue
                kind = r.get("kind")
                if kind not in _VALID_KINDS:
                    continue
                by_version[v] = Reaction(
                    kind=kind,
                    at=float(r.get("at", 0.0)),
                    reason=r.get("reason"),
                )

    # Invalidate entries pointing at missing version dirs.
    cleaned = {v: r for v, r in by_version.items()
               if _version_dir_exists(slug, sub_project, v, out_root)}
    reactions = Reactions(
        schema_version=REACTIONS_SCHEMA_VERSION,
        slug=data.get("slug", slug),
        sub_project=data.get("sub_project") or sub_project,
        by_version=cleaned,
        project_cluster_id=(data.get("project_cluster_id")
                            or _cluster_id(slug)),
    )
    if len(cleaned) != len(by_version) or "base_version" in data:
        # Rewrite the sidecar: either we dropped stale entries or we
        # migrated from the v1 schema. Keep the file in the new shape.
        if cleaned:
            _save_reactions(reactions, out_root)
        else:
            try:
                path.unlink()
            except OSError:
                pass
    return reactions


def _save_reactions(reactions: Reactions, out_root: str = "out") -> None:
    path = _reactions_path(reactions.slug, reactions.sub_project, out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(reactions.to_json(), indent=2),
        encoding="utf-8",
    )


def set_reaction(slug: str,
                 version: int,
                 kind: str,
                 sub_project: Optional[str] = None,
                 reason: Optional[str] = None,
                 out_root: str = "out") -> Reactions:
    """Set a ``like`` or ``dislike`` on ``v{version}``.

    Invariants enforced:

    - Single like per project. Setting ``kind="like"`` on v{N}
      removes any other version's ``kind="like"`` entry first.
    - A version can't hold both kinds. Setting a reaction overwrites
      any prior reaction on the same version.

    Idempotent. Re-calling with the same (version, kind) refreshes
    ``at`` and ``reason`` without other side effects.
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be 'like' or 'dislike', got {kind!r}")
    if version < 1:
        raise ValueError("version must be >= 1")
    reactions = load_reactions(slug, sub_project, out_root)
    if kind == LIKE:
        # Single-like invariant: clear any existing like elsewhere.
        reactions.by_version = {
            v: r for v, r in reactions.by_version.items()
            if r.kind != LIKE
        }
    reactions.by_version[_version_str(version)] = Reaction(
        kind=kind,
        at=time.time(),
        reason=reason,
    )
    _save_reactions(reactions, out_root)
    return reactions


def clear_reaction(slug: str,
                   version: int,
                   sub_project: Optional[str] = None,
                   out_root: str = "out") -> bool:
    """Remove whatever reaction is on ``v{version}``.

    Returns True when a reaction was removed, False when none existed.
    Idempotent — a second call is not an error. When the sidecar
    becomes empty, it is deleted (keeps ``out/`` clean).
    """
    reactions = load_reactions(slug, sub_project, out_root)
    key = _version_str(version)
    if key not in reactions.by_version:
        return False
    del reactions.by_version[key]
    if reactions.by_version:
        _save_reactions(reactions, out_root)
    else:
        path = _reactions_path(slug, sub_project, out_root)
        try:
            path.unlink()
        except OSError:
            pass
    return True


# --- convenience wrappers used by callers + tests ------------------

@dataclass
class Like:
    """Flat view of the currently-liked version, for callers that only
    care about the pin (REST ``GET /likes``, PA_Runtime base lookup).
    Derived from ``Reactions``; not stored directly.
    """
    schema_version: int
    slug: str
    base_version: str
    liked_at: float
    sub_project: Optional[str] = None
    reason: Optional[str] = None
    project_cluster_id: Optional[str] = None

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def is_active(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.time()
        return (now - self.liked_at) <= ACTIVE_LIKE_WINDOW_SECONDS


def load_like(slug: str,
              sub_project: Optional[str] = None,
              out_root: str = "out") -> Optional[Like]:
    """Return the currently-liked version as a flat ``Like``, or None."""
    reactions = load_reactions(slug, sub_project, out_root)
    v = reactions.liked_version()
    if v is None:
        return None
    r = reactions.by_version[v]
    return Like(
        schema_version=REACTIONS_SCHEMA_VERSION,
        slug=reactions.slug,
        sub_project=reactions.sub_project,
        base_version=v,
        liked_at=r.at,
        reason=r.reason,
        project_cluster_id=reactions.project_cluster_id,
    )


def save_like(slug: str,
              version: int,
              sub_project: Optional[str] = None,
              reason: Optional[str] = None,
              out_root: str = "out") -> Like:
    """Pin ``v{version}`` as the base. Thin wrapper over ``set_reaction``
    that returns the flat ``Like`` view.
    """
    set_reaction(slug, version, LIKE, sub_project=sub_project,
                 reason=reason, out_root=out_root)
    like = load_like(slug, sub_project, out_root)
    assert like is not None
    return like


def save_dislike(slug: str,
                 version: int,
                 sub_project: Optional[str] = None,
                 reason: Optional[str] = None,
                 out_root: str = "out") -> Reactions:
    """Mark ``v{version}`` as explicitly rejected.

    Multiple dislikes allowed per project. Unlike a like, a dislike
    does not select a base — it only excludes the version from base
    resolution.
    """
    return set_reaction(slug, version, DISLIKE, sub_project=sub_project,
                        reason=reason, out_root=out_root)


def remove_like(slug: str,
                sub_project: Optional[str] = None,
                out_root: str = "out") -> bool:
    """Unpin — clear whichever version currently holds the like.

    Returns True if a like was removed, False if none existed.
    """
    reactions = load_reactions(slug, sub_project, out_root)
    v = reactions.liked_version()
    if v is None:
        return False
    n = _version_int(v)
    if n is None:
        return False
    return clear_reaction(slug, n, sub_project, out_root)


def resolve_base_version(slug: str,
                         sub_project: Optional[str],
                         default_version: int,
                         out_root: str = "out") -> tuple[int, Optional[Like]]:
    """Resolve the base version for an iterative-refinement turn.

    Order of precedence:

    1. If a like is present, the liked version wins.
    2. Otherwise the ``default_version`` is returned unchanged IF it
       is not in the disliked set. If it IS disliked, we step down to
       the most-recent non-disliked version in the project.
    3. Failing all else, return the default.

    Returns ``(version, like_or_None)``. ``like_or_None`` is the flat
    ``Like`` when a pin drove the decision; ``None`` when the default
    or a dislike-fallback drove it. The caller can log the override
    or surface it in the UI.
    """
    reactions = load_reactions(slug, sub_project, out_root)
    liked = reactions.liked_version()
    if liked is not None:
        n = _version_int(liked)
        if n is not None:
            r = reactions.by_version[liked]
            return n, Like(
                schema_version=REACTIONS_SCHEMA_VERSION,
                slug=reactions.slug,
                sub_project=reactions.sub_project,
                base_version=liked,
                liked_at=r.at,
                reason=r.reason,
                project_cluster_id=reactions.project_cluster_id,
            )
    disliked = set(reactions.disliked_versions())
    if _version_str(default_version) not in disliked:
        return default_version, None
    # Step down past consecutive dislikes to the most-recent acceptable
    # version that still exists on disk.
    from src.skills.slug_resolver import versioned_dir
    for candidate in range(default_version - 1, 0, -1):
        key = _version_str(candidate)
        if key in disliked:
            continue
        if Path(versioned_dir(slug, sub_project, candidate,
                              out_root)).is_dir():
            return candidate, None
    # All candidates disliked or missing — fall through to the default,
    # and let the caller handle the "everything disliked" corner.
    return default_version, None


def find_cluster_like(slug: str,
                      out_root: str = "out") -> Optional[Like]:
    """Return a fresh like from any slug in the same cluster as ``slug``.

    Used by the anti-slug-spawn check (design §1.1). Cluster membership
    is decided by ``_slugs_same_cluster`` — significant-token overlap
    after stopword filtering — so the redirect fires not just for
    prefix-matched siblings (``rubiks-cube-sim`` ↔ ``rubiks-cube-demo``)
    but also for slug-drift cases where the picker emits an action-verb
    slug for a fix turn (``fix-mathjax-preview`` ↔ ``mathjax-editor``),
    which the previous prefix-only heuristic missed (see the conv6
    acceptance-test note on #375).

    Returns the most-recent active like across cluster siblings, or
    None when no sibling carries a fresh active pin.
    """
    if not slug:
        return None
    root = Path(out_root)
    if not root.is_dir():
        return None
    query_tokens = _significant_tokens(slug)
    if not query_tokens:
        return None
    best: Optional[Like] = None
    now = time.time()
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if child.name == slug:
            # Same slug — not a cluster *sibling*. The ``load_like``
            # path in PA_Runtime handles self-lookups separately; the
            # cluster check exists for redirect-to-other-slug cases.
            continue
        if not _slugs_same_cluster(slug, child.name):
            continue
        like = load_like(child.name, None, out_root)
        if like is None or not like.is_active(now):
            continue
        if best is None or like.liked_at > best.liked_at:
            best = like
    return best


# --- preferences (free-form feature-level must_preserve / must_avoid) ---

@dataclass
class Preferences:
    schema_version: int
    slug: str
    must_preserve: list[str]
    must_avoid: list[str]
    sub_project: Optional[str] = None

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


def load_preferences(slug: str,
                     sub_project: Optional[str] = None,
                     out_root: str = "out") -> Preferences:
    """Return current preferences. Always returns a ``Preferences`` —
    missing sidecar yields empty lists.
    """
    path = _prefs_path(slug, sub_project, out_root)
    if not path.is_file():
        return Preferences(
            schema_version=PREFERENCES_SCHEMA_VERSION,
            slug=slug,
            sub_project=sub_project,
            must_preserve=[],
            must_avoid=[],
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Preferences(
            schema_version=PREFERENCES_SCHEMA_VERSION,
            slug=slug,
            sub_project=sub_project,
            must_preserve=[],
            must_avoid=[],
        )
    return Preferences(
        schema_version=data.get("schema_version", PREFERENCES_SCHEMA_VERSION),
        slug=data.get("slug", slug),
        sub_project=data.get("sub_project") or sub_project,
        must_preserve=list(data.get("must_preserve") or []),
        must_avoid=list(data.get("must_avoid") or []),
    )


def add_preference(slug: str,
                   entry: str,
                   kind: str = "preserve",
                   sub_project: Optional[str] = None,
                   out_root: str = "out") -> Preferences:
    """Append an entry to ``must_preserve`` or ``must_avoid``.

    Contradiction handling: adding the same entry to the opposite list
    removes it from the current one — later declaration wins. Duplicates
    are deduped.
    """
    if kind not in ("preserve", "avoid"):
        raise ValueError(f"kind must be 'preserve' or 'avoid', got {kind!r}")
    entry = (entry or "").strip()
    if not entry:
        return load_preferences(slug, sub_project, out_root)
    prefs = load_preferences(slug, sub_project, out_root)
    target = prefs.must_preserve if kind == "preserve" else prefs.must_avoid
    other = prefs.must_avoid if kind == "preserve" else prefs.must_preserve
    if entry in other:
        other.remove(entry)
    if entry not in target:
        target.append(entry)
    _save_preferences(prefs, out_root)
    return prefs


def remove_preference(slug: str,
                      entry: str,
                      sub_project: Optional[str] = None,
                      out_root: str = "out") -> Preferences:
    """Remove ``entry`` from both lists if present. Idempotent."""
    entry = (entry or "").strip()
    prefs = load_preferences(slug, sub_project, out_root)
    if not entry:
        return prefs
    if entry in prefs.must_preserve:
        prefs.must_preserve.remove(entry)
    if entry in prefs.must_avoid:
        prefs.must_avoid.remove(entry)
    _save_preferences(prefs, out_root)
    return prefs


def _save_preferences(prefs: Preferences, out_root: str = "out") -> None:
    path = _prefs_path(prefs.slug, prefs.sub_project, out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prefs.to_json(), indent=2), encoding="utf-8")
