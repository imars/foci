"""Tests for the discussion/question gate that vetoes pipeline dispatch.

Context: an 11-turn E2E run on the ``unruffled-franklin-e0284b`` worktree
dispatched a full pipeline on T2's prompt:

    "Good ideas. Let's actually build a pomodoro timer with a task list.
     Before we start, what features would you put in v1 vs leave for later?"

The user was explicitly deferring the build ("Before we start") to discuss
scope. Both the keyword heuristic (``_wants_build``) and the planner LLM
ignored the deferral and ran the full architect → coder → tester ladder,
which failed with repeated SCRIPT EXECUTION ERROR after 82.4 s.

The discussion gate catches:
- "Before we start/build/begin … <question>?" — explicit deferral
- Pure interrogatives ("what features should v1 have?", "should we add
  dark mode?", "which icon set do you recommend?")

It does NOT fire on polite-imperative build requests ("can you build me
a tetris clone?") — those stay as build intents.
"""
import pytest

from src.api.intent import classify as classify_intent


# Local shims for the legacy detectors. The detectors moved to
# src.api.intent in the consolidation refactor; these wrappers keep the
# discussion-gate test bodies readable. intent.py owns the regex.

def _is_discussion_question(prompt: str) -> bool:
    return classify_intent(prompt).is_discussion_question


def _wants_build(prompt: str, has_prior_build: bool = False) -> bool:
    return classify_intent(prompt).runtime_wants_build(
        has_prior_build=has_prior_build)


# ── Discussion/defer prompts: must route to chat ───────────────────────────

@pytest.mark.parametrize("msg", [
    # The canonical T2 prompt from the pomo4 E2E run.
    "Good ideas. Let's actually build a pomodoro timer with a task list. "
    "Before we start, what features would you put in v1 vs leave for later?",
    # Bare form from the task description.
    "what features should v1 have?",
    # Sibling deferral phrasings.
    "Let's build a todo app. Before we begin, which framework would you pick?",
    "Before we start, what should the MVP include?",
    "Before we build it, how about we sketch the data model first?",
    "Quick question first — should we support mobile?",
    "One question first: what icon set do you recommend?",
    # Pure interrogatives, no deferral marker.
    "which features would be v1-critical?",
    "what should the MVP include?",
    "should we include a dark mode toggle?",
    "could we skip the backend for now?",
    "how about we use Preact instead of React?",
    "what do you think about using SQLite?",
    "thoughts on using Tailwind?",
    "any thoughts on the color palette?",
    "would you recommend a local-first approach?",
    # Mixed prompt: question followed by a trailing length directive.
    # Previously knocked out of discussion mode because it doesn't end
    # with "?". Now caught via the deferral + contains-"?" path.
    "Hi Loki — I want to build an equation editor and solver. "
    "Before we start, what's a sensible v1 scope, and what should we "
    "leave for later iterations? Two short paragraphs.",
    # Same shape, no deferral marker, caught via the any-sentence
    # interrogative scan.
    "I'm thinking about a markdown note app. What should v1 include? "
    "Keep it brief.",
    # "what's a sensible …?" alone, trailing format hint.
    "what's a sensible v1 scope? One paragraph please.",
])
def test_discussion_prompts_route_to_chat(msg):
    assert _is_discussion_question(msg) is True, (
        f"expected discussion gate to fire for: {msg!r}"
    )


# ── Build requests: must NOT be caught by the discussion gate ──────────────

@pytest.mark.parametrize("msg", [
    # Canonical imperative builds.
    "build me a tetris clone",
    "create a todo app with React",
    "make a CRM for dentists",
    "generate a PDF report from this JSON",
    # Polite imperatives ending with "?" — still build intents.
    "can you build me a tetris clone?",
    "could you create a todo app for me?",
    "would you make a snake game in vanilla JS?",
    "will you generate a markdown report?",
    # Deferral phrase but no question mark — not a discussion.
    "Before we start building the pomodoro timer, let me know if you need any libraries.",
    # Confirmations and non-questions.
    "yes",
    "go ahead",
    "let's build it",
    "do it",
])
def test_build_and_neutral_prompts_not_discussion(msg):
    assert _is_discussion_question(msg) is False, (
        f"expected discussion gate NOT to fire for: {msg!r}"
    )


# ── _wants_build interaction: gate must veto mixed-intent prompts ──────────

def test_wants_build_vetoes_t2_pattern():
    """The T2 prompt contains 'build a pomodoro timer' which ``_wants_build``
    would normally accept, but the deferral marker + "?" must flip it to
    False so the proactivity override doesn't dispatch the pipeline."""
    t2 = (
        "Good ideas. Let's actually build a pomodoro timer with a task "
        "list. Before we start, what features would you put in v1 vs "
        "leave for later?"
    )
    assert _wants_build(t2) is False


def test_wants_build_still_accepts_plain_builds():
    """Sanity: the gate must not regress the happy path."""
    assert _wants_build("build a pomodoro timer") is True
    assert _wants_build("make me a snake game in vanilla JS") is True
    assert _wants_build("create a todo app with React") is True


def test_wants_build_accepts_polite_imperative_with_question_mark():
    """"Can you build X?" is a build request even though it ends with '?'."""
    assert _wants_build("can you build me a tetris clone?") is True
    assert _wants_build("could you create a todo app?") is True


# ── Edge cases ─────────────────────────────────────────────────────────────

def test_empty_and_whitespace():
    assert _is_discussion_question("") is False
    assert _is_discussion_question("   \n\t  ") is False


def test_casing_is_normalised():
    assert _is_discussion_question("WHAT FEATURES SHOULD V1 HAVE?") is True
    assert _is_discussion_question(
        "BEFORE WE START, WHAT SHOULD V1 INCLUDE?") is True


def test_deferral_without_question_not_discussion():
    # Deferral marker alone is not enough — the user must actually be
    # asking something. A statement like "Before we start, I want to flag…"
    # is still build-adjacent prose.
    assert _is_discussion_question(
        "Before we start, I want to flag that mobile is out of scope."
    ) is False


def test_question_without_discussion_interrogative_not_discussion():
    # A random question mark on an otherwise-directive prompt shouldn't
    # trip the gate. "build me X, ok?" ends with "?" but opens imperatively.
    assert _is_discussion_question("build me a tetris clone, ok?") is False


def test_trailing_length_directive_does_not_knock_out_discussion():
    """Regression: a mid-prompt question followed by a length/format
    directive like "Two short paragraphs." used to fail detection
    because the prompt no longer ended with "?". The equation-editor
    T1 prompt from ``unruffled-franklin-e0284b`` hit this exact shape.
    """
    msg = (
        "Hi Loki — I want to build an equation editor and solver. "
        "Before we start, what's a sensible v1 scope, and what should we "
        "leave for later iterations? Two short paragraphs."
    )
    assert _is_discussion_question(msg) is True
