"""Tests for the build-intent matcher used by the Loki proactivity override.

Context: the old inline heuristic was a plain substring check against a list
of build keywords ("build", "app", "file", ...). Messages like
"Hi Loki — what's a fun web app to build today?" matched on both "build"
and "app", so the planner routed casual openers into the full build
pipeline. An 11-turn E2E run surfaced this as a recurring false-positive.

The tightened matcher rejects:
  - greeting-only openers with no concrete target
  - suggestion-seeking phrasing ("what's a fun X?", "got any ideas?")
  - vague targets ("make something fun")

It still accepts explicit build requests even when they start with a
greeting ("hey, build me a tetris clone").
"""
import pytest

from src.api.intent import classify as classify_intent


def _wants_build(prompt: str, has_prior_build: bool = False) -> bool:
    """Local shim for the legacy detector. The runtime force-dispatch
    decision moved to ``IntentResult.runtime_wants_build`` in the
    consolidation refactor; this wrapper keeps the runtime-conservative
    test bodies below readable."""
    return classify_intent(prompt).runtime_wants_build(
        has_prior_build=has_prior_build)


# ── Positive cases: must still route to build ──────────────────────────────

@pytest.mark.parametrize("msg", [
    "build me a tetris clone",
    "Build me a Tetris clone.",
    "create a todo app with React",
    "make a CRM for dentists",
    "generate a PDF report from this JSON",
    "write me a python script that converts csv to json",
    "implement a login form with email and password",
    "produce a one-page app that tracks habits",
    "build a url shortener, no frontend needed",
    "hey, build me a tetris clone",  # greeting but with concrete target
    "hi loki — make a snake game in vanilla JS please",
])
def test_positive_build_requests(msg):
    assert _wants_build(msg) is True, (
        f"expected build intent for: {msg!r}"
    )


# ── Negative cases: must NOT route to build ────────────────────────────────

@pytest.mark.parametrize("msg", [
    # Greetings, no target
    "hi",
    "hello",
    "hey loki",
    "yo",
    "good morning",
    "howdy",
    # The canonical opener from the E2E run
    "Hi Loki — what's a fun web app to build today?",
    "hi loki, what's a fun app to build?",
    "hello! what's a cool project to build this weekend?",
    # Suggestion-seeking phrasing without greeting
    "what should I build today?",
    "what could we build together?",
    "what can you build for me?",
    "what do you want to build?",
    "what to build next?",
    "got any ideas?",
    "have any ideas for an app?",
    "any suggestions?",
    "suggest something fun to build",
    "recommend an app I could code up",
    "what kind of app should we make?",
    # Vague targets
    "make something fun",
    "build something cool",
    "create anything interesting",
    "build whatever you think is best",
    # No build keyword at all
    "how are you today?",
    "what's the weather like?",
    "tell me a joke",
])
def test_negative_openers_and_suggestions(msg):
    assert _wants_build(msg) is False, (
        f"expected NOT-build for: {msg!r}"
    )


# ── Iterative keywords: only count when session has prior build ────────────

@pytest.mark.parametrize("msg", [
    "fix the bug in the login form",
    "add a dark mode toggle",
    "change the color to blue",
    "refactor the api module",
    "improve the performance",
])
def test_iterative_only_with_prior_build(msg):
    # Fresh session — iterative words should not force pipeline.
    assert _wants_build(msg, has_prior_build=False) is False
    # With prior build context, same words do trigger.
    assert _wants_build(msg, has_prior_build=True) is True


# ── Edge cases ─────────────────────────────────────────────────────────────

def test_empty_string():
    assert _wants_build("") is False


def test_whitespace_only():
    assert _wants_build("   \n\t  ") is False


def test_greeting_with_concrete_target_still_builds():
    # The greeting filter must not strip real build requests.
    assert _wants_build("hey! build me a flappy bird clone") is True
    assert _wants_build("hi loki, please create a todo list app") is True


def test_casing_is_normalised():
    assert _wants_build("BUILD ME A TETRIS CLONE") is True
    assert _wants_build("HI LOKI — WHAT'S A FUN APP TO BUILD?") is False


def test_confirmation_words_are_not_the_matcher_s_job():
    # "yes" / "go ahead" / "do it" routing lives in _CONFIRMATION_WORDS on
    # the runtime, not in _wants_build. This matcher only handles explicit
    # build phrasing. The word "make" in "make it" still counts as build
    # intent because we can't disambiguate without confirmation context.
    assert _wants_build("yes") is False
    assert _wants_build("go ahead") is False
    # "do it" contains "do" but not a build verb on its own
    assert _wants_build("do it") is False
