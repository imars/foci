"""Unit tests for ``src/skills/slug_tokens.py`` — the shared stopword
set and token-overlap helpers consumed by both
``src/skills/likes.py`` (likes cluster match) and
``src/api/runtime_wrapper.py::_determine_iterative_mode``.
"""
import pytest

from src.skills.slug_tokens import (
    SLUG_STOPWORDS,
    significant_tokens,
    slugs_share_tokens,
)


# --- SLUG_STOPWORDS --------------------------------------------------


def test_stopwords_is_frozenset():
    assert isinstance(SLUG_STOPWORDS, frozenset)


@pytest.mark.parametrize("word", [
    # Structural / format / generic — present in both prior sets.
    "the", "a", "an", "latex", "html", "python", "web", "app",
    "simple", "basic", "hello", "world", "template", "document",
    "file", "code", "script", "project", "new", "test",
    # Union-only (previously only in likes.py).
    "js", "javascript", "fix", "update", "build", "add", "make",
    "create", "demo", "example", "sample",
])
def test_stopwords_contains_expected_members(word):
    assert word in SLUG_STOPWORDS


@pytest.mark.parametrize("word", [
    "mathjax", "rubiks", "equation", "solver", "tetris", "pomodoro",
    "timer", "cube", "editor", "preview",
])
def test_stopwords_excludes_discriminating_tokens(word):
    assert word not in SLUG_STOPWORDS


# --- significant_tokens ---------------------------------------------


@pytest.mark.parametrize("slug,expected", [
    ("rubiks-cube-demo", frozenset({"rubiks", "cube"})),     # "demo" filtered
    ("fix-mathjax-preview", frozenset({"mathjax", "preview"})),  # "fix" filtered
    ("mathjax-editor", frozenset({"mathjax", "editor"})),
    ("equation-solver", frozenset({"equation", "solver"})),
    ("foo", frozenset({"foo"})),                              # single token
    ("", frozenset()),                                         # empty slug
    ("update-the-html", frozenset()),                          # all stopwords
    ("build-simple-test", frozenset()),
    ("fix", frozenset()),                                      # single stopword
    ("--foo--bar--", frozenset({"foo", "bar"})),               # empty-segment tolerance
])
def test_significant_tokens(slug, expected):
    assert significant_tokens(slug) == expected


def test_significant_tokens_returns_frozenset():
    assert isinstance(significant_tokens("rubiks-cube"), frozenset)
    assert isinstance(significant_tokens(""), frozenset)


# --- slugs_share_tokens ---------------------------------------------


@pytest.mark.parametrize("a,b,expected", [
    # Shared discriminating token.
    ("rubiks-cube-demo", "rubiks-cube-sim", True),       # share rubiks, cube
    ("fix-mathjax-preview", "mathjax-editor", True),     # share mathjax
    # No overlap at all.
    ("pomodoro-timer", "mathjax-editor", False),
    # Overlap is ONLY on stopwords — not a cluster.
    ("fix-the-build", "add-a-test", False),
    ("build-simple-app", "create-new-app", False),       # all tokens stopwords
    # Same non-empty slug is trivially a cluster.
    ("equation-solver", "equation-solver", True),
    # Either side empty or all-stopwords → can't cluster.
    ("", "foo", False),
    ("foo", "", False),
    ("", "", False),
    ("html-template", "pomodoro-timer", False),          # one side empty tokens
    # Single-token slugs.
    ("foo", "foo", True),
    ("foo", "bar", False),
    ("foo", "foo-bar", True),
])
def test_slugs_share_tokens(a, b, expected):
    assert slugs_share_tokens(a, b) is expected


def test_slugs_share_tokens_is_symmetric():
    pairs = [
        ("rubiks-cube-demo", "rubiks-cube-sim"),
        ("fix-mathjax-preview", "mathjax-editor"),
        ("pomodoro-timer", "mathjax-editor"),
        ("fix-the-build", "add-a-test"),
        ("", "foo"),
    ]
    for a, b in pairs:
        assert slugs_share_tokens(a, b) == slugs_share_tokens(b, a)
