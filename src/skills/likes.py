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

import contextlib
import fcntl
import json
import os
import re
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

from src.skills.slug_resolver import project_dir
from src.skills.slug_tokens import (
    SLUG_STOPWORDS,
    significant_tokens,
    slugs_share_tokens,
)

# Backward-compat aliases — older tests / callers imported the
# underscored names directly from this module. The canonical location
# is now ``src.skills.slug_tokens``.
_CLUSTER_STOPWORDS = SLUG_STOPWORDS
_significant_tokens = significant_tokens
_slugs_same_cluster = slugs_share_tokens

LIKES_FILENAME = ".likes.json"
PREFERENCES_FILENAME = ".preferences.json"
# Cross-slug index lives at the out/ root (design §2.8 option (a)).
# One row per slug that has ever carried a reaction — read by the
# anti-slug-spawn hook after its cluster-sibling lookup misses, and
# by any future "history view" UI. Rebuildable from per-project
# sidecars, so a stale or missing index is never a correctness issue.
LIKES_INDEX_FILENAME = "likes_index.json"
LIKES_INDEX_LOCK_FILENAME = ".likes_index.lock"
LIKES_INDEX_SCHEMA_VERSION = 1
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


_TEXT_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize_text(text: Optional[str]) -> frozenset[str]:
    """Tokenize free-form prose (prompts, descriptions) and strip
    stopwords. Unlike ``_significant_tokens`` which splits a kebab
    slug on ``-``, this splits on any non-alphanumeric run — a user
    prompt like "build me a rubik's cube simulator with three.js"
    tokenises to ``{rubik, cube, simulator, three, js}`` before
    stopword filtering.

    Uses the same ``_CLUSTER_STOPWORDS`` set as the slug clusterer so
    description-based lookups agree with cluster-sibling lookups on
    which tokens actually discriminate between projects.
    """
    if not text:
        return frozenset()
    raw = _TEXT_TOKEN_RE.findall(text.lower())
    return frozenset(t for t in raw if t and t not in _CLUSTER_STOPWORDS)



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
    update_likes_index(slug, sub_project, reactions, out_root=out_root)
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
              prompt: Optional[str] = None,
              out_root: str = "out") -> Like:
    """Pin ``v{version}`` as the base. Thin wrapper over ``set_reaction``
    that returns the flat ``Like`` view.

    ``prompt`` is the user's most recent successful build/fix prompt for
    this slug. When supplied it feeds into the cross-slug
    ``likes_index.json`` as ``last_seen_prompt`` + derived ``keywords``,
    which power description-based referent resolution across slug
    history (design §2.8). Omit when unknown — existing index keywords
    are preserved.
    """
    reactions = set_reaction(slug, version, LIKE, sub_project=sub_project,
                             reason=reason, out_root=out_root)
    update_likes_index(slug, sub_project, reactions,
                       prompt=prompt, out_root=out_root)
    like = load_like(slug, sub_project, out_root)
    assert like is not None
    return like


def save_dislike(slug: str,
                 version: int,
                 sub_project: Optional[str] = None,
                 reason: Optional[str] = None,
                 prompt: Optional[str] = None,
                 out_root: str = "out") -> Reactions:
    """Mark ``v{version}`` as explicitly rejected.

    Multiple dislikes allowed per project. Unlike a like, a dislike
    does not select a base — it only excludes the version from base
    resolution. ``prompt`` is optional context for the cross-slug
    index (see ``save_like``).
    """
    reactions = set_reaction(slug, version, DISLIKE,
                             sub_project=sub_project,
                             reason=reason, out_root=out_root)
    update_likes_index(slug, sub_project, reactions,
                       prompt=prompt, out_root=out_root)
    return reactions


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


# --- cross-slug likes index (design §2.8 option (a)) ----------------
#
# ``out/likes_index.json`` is a flat list of every slug that has ever
# held a reaction, plus enough context (significant tokens from the
# slug, tokens from the last successful build prompt, timestamp) to
# resolve "the X one from earlier" across slug history — even when
# the older slug shares no token overlap with the active one. The
# per-project ``.likes.json`` sidecars remain the source of truth;
# the index is a convenience rebuildable from them.


def _index_path(out_root: str = "out") -> Path:
    return Path(out_root) / LIKES_INDEX_FILENAME


def _index_lock_path(out_root: str = "out") -> Path:
    return Path(out_root) / LIKES_INDEX_LOCK_FILENAME


@contextlib.contextmanager
def _index_locked(out_root: str = "out"):
    """Advisory-lock the likes index for read-modify-write.

    Uses ``fcntl.flock`` on a sibling ``.likes_index.lock`` file at
    ``out/`` root. The lock file itself is never the source of truth —
    it only serialises concurrent mutators so two ``save_like`` calls
    don't stomp each other's upserts. Readers that don't mutate do not
    need the lock.
    """
    lock_path = _index_lock_path(out_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_index_raw(out_root: str = "out") -> dict:
    """Read the index file without acquiring the lock.

    Safe for read-only callers because writers use atomic rename —
    readers either see the pre-write snapshot or the post-write one,
    never a partial file.
    """
    path = _index_path(out_root)
    if not path.is_file():
        return {"schema_version": LIKES_INDEX_SCHEMA_VERSION, "entries": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": LIKES_INDEX_SCHEMA_VERSION, "entries": []}
    if not isinstance(data, dict):
        return {"schema_version": LIKES_INDEX_SCHEMA_VERSION, "entries": []}
    entries = data.get("entries")
    if not isinstance(entries, list):
        entries = []
    return {
        "schema_version": data.get(
            "schema_version", LIKES_INDEX_SCHEMA_VERSION),
        "entries": [e for e in entries if isinstance(e, dict)],
    }


def _atomic_write_index(data: dict, out_root: str = "out") -> None:
    path = _index_path(out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{time.time_ns()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_likes_index(out_root: str = "out") -> dict:
    """Public read view of the cross-slug index.

    Returns a dict ``{"schema_version", "entries": [...]}`` — always a
    well-formed shape, even if the file is missing or corrupt. Callers
    (REST, CLI, future history UI) treat an empty list as "nothing
    pinned yet" rather than an error.
    """
    return _read_index_raw(out_root)


def _index_keywords(slug: str, prompt: Optional[str]) -> list[str]:
    """Derive the keyword set stored on an index entry.

    Union of significant tokens from the slug and from the most recent
    successful build prompt (if known). Sorted for stable JSON output.
    """
    tokens = set(_significant_tokens(slug))
    tokens |= set(_tokenize_text(prompt))
    return sorted(tokens)


def update_likes_index(slug: str,
                       sub_project: Optional[str],
                       reactions: "Reactions",
                       prompt: Optional[str] = None,
                       out_root: str = "out") -> None:
    """Upsert or remove the index row for ``(slug, sub_project)``.

    Called after ``save_like`` / ``save_dislike`` / ``clear_reaction``
    succeed. Runs under an exclusive lock so concurrent writers produce
    a consistent final state. Silently no-ops on OS errors — the index
    is a convenience and must never block a successful reaction write.

    ``prompt`` is the user's most recent build/fix utterance. When
    supplied it updates both ``last_seen_prompt`` and the derived
    ``keywords``. When omitted (the common case from a REST like
    click), the prior values on the entry are preserved.
    """
    try:
        with _index_locked(out_root):
            data = _read_index_raw(out_root)
            entries: list[dict] = list(data.get("entries") or [])
            # Locate an existing row, if any.
            row_idx = None
            for i, e in enumerate(entries):
                if (e.get("slug") == slug
                        and (e.get("sub_project") or None)
                        == (sub_project or None)):
                    row_idx = i
                    break
            liked_versions = sorted(
                [v for v, r in reactions.by_version.items()
                 if r.kind == LIKE])
            disliked_versions = sorted(
                [v for v, r in reactions.by_version.items()
                 if r.kind == DISLIKE])
            if not liked_versions and not disliked_versions:
                # No reactions left → drop the row entirely so the
                # index stays a positive list rather than accumulating
                # tombstones.
                if row_idx is not None:
                    entries.pop(row_idx)
                    _atomic_write_index(
                        {"schema_version": LIKES_INDEX_SCHEMA_VERSION,
                         "entries": entries},
                        out_root)
                return
            # Most-recent reaction drives ``liked_at`` — used as the
            # recency tiebreaker in description lookups.
            latest_at = max(
                (r.at for r in reactions.by_version.values()),
                default=time.time())
            prior = entries[row_idx] if row_idx is not None else {}
            row = {
                "slug": slug,
                "sub_project": sub_project,
                "liked_versions": liked_versions,
                "disliked_versions": disliked_versions,
                "liked_at": latest_at,
                "keywords": (
                    _index_keywords(slug, prompt)
                    if prompt is not None
                    else (prior.get("keywords")
                          or _index_keywords(slug, None))),
                "last_seen_prompt": (
                    prompt if prompt is not None
                    else prior.get("last_seen_prompt")),
            }
            if row_idx is None:
                entries.append(row)
            else:
                entries[row_idx] = row
            _atomic_write_index(
                {"schema_version": LIKES_INDEX_SCHEMA_VERSION,
                 "entries": entries},
                out_root)
    except OSError:
        # Convenience-only resource. A full disk or permission error
        # must not propagate out of a reaction write.
        return


def find_like_by_description(description: str,
                             out_root: str = "out",
                             min_overlap: int = 1) -> Optional[Like]:
    """Resolve a natural-language reference to a past like.

    Tokenises ``description`` with ``_tokenize_text`` (same stopword
    filter as cluster matching), scores each index entry that carries
    an active like by keyword-overlap count, and returns the winner as
    a flat ``Like`` loaded from the per-project sidecar (source of
    truth). Ties on overlap break by ``liked_at`` descending.

    Returns ``None`` when the description tokenises to nothing (all
    stopwords), when the index is empty, or when no entry reaches
    ``min_overlap`` shared tokens.

    Only entries that currently hold a like are considered — a row
    that exists solely because of dislikes is not a pin target. The
    per-sidecar ``load_like`` call is authoritative; if the sidecar
    has been unpinned since the index was last written, that entry is
    skipped silently (index drift is self-healing on next mutation).
    """
    query = _tokenize_text(description)
    if not query:
        return None
    data = _read_index_raw(out_root)
    best: Optional[Like] = None
    best_overlap = 0
    best_at = -1.0
    for entry in data.get("entries") or []:
        keywords = set(entry.get("keywords") or [])
        overlap = len(query & keywords)
        if overlap < min_overlap:
            continue
        liked_versions = entry.get("liked_versions") or []
        if not liked_versions:
            continue
        slug = entry.get("slug")
        if not isinstance(slug, str):
            continue
        sub = entry.get("sub_project")
        like = load_like(slug, sub_project=sub, out_root=out_root)
        if like is None:
            # Sidecar has since been unpinned; ignore this stale row.
            continue
        liked_at = float(entry.get("liked_at") or like.liked_at or 0.0)
        if (overlap > best_overlap
                or (overlap == best_overlap and liked_at > best_at)):
            best = like
            best_overlap = overlap
            best_at = liked_at
    return best
