"""Shared helpers for slug tokenisation and cluster-membership checks.

Two call sites used to carry their own copies of the same stopword set
— ``src/skills/likes.py`` (likes cluster match) and
``src/api/runtime_wrapper.py::_determine_iterative_mode`` (iterative-
mode gate). They had already drifted by the time this module landed;
consolidating here keeps a single source of truth so the likes cluster
match and the iterative-mode gate agree on what counts as "same
project".

``SLUG_STOPWORDS`` is the union of the two prior sets — err on the
side of including everything either side had. A slug like
``fix-mathjax-preview`` should share a cluster with ``mathjax-editor``:
the discriminating token is ``mathjax``, not ``fix`` or ``preview``.
"""
from __future__ import annotations

# Canonical stopword set for slug-token overlap checks. Union of the
# two prior inline sets (likes.py + runtime_wrapper.py) — widens
# runtime_wrapper's set to match likes.py, which was already the
# broader of the two.
SLUG_STOPWORDS: frozenset[str] = frozenset({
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


def significant_tokens(slug: str) -> frozenset[str]:
    """Split a slug on ``-`` and drop stopwords.

    An empty slug or one that consists entirely of stopwords returns
    an empty frozenset; callers treat that as "can't cluster reliably"
    and fall back to exact-slug matching or decline to redirect.
    """
    if not slug:
        return frozenset()
    return frozenset(
        t for t in slug.split("-")
        if t and t not in SLUG_STOPWORDS
    )


def slugs_share_tokens(a: str, b: str) -> bool:
    """Return True iff ``a`` and ``b`` share at least one significant
    token (or are the same non-empty slug).

    Two empty / all-stopword slugs don't cluster — there's nothing
    discriminating to match on.
    """
    if not a or not b or a == b:
        return a == b and bool(a)
    ta = significant_tokens(a)
    tb = significant_tokens(b)
    if not ta or not tb:
        return False
    return bool(ta & tb)
