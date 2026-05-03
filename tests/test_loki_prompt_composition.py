"""Tests for the dynamic SYSTEM_PROMPT composer (focus_018+ refactor).

Verifies that:
  * the core sections render at every level
  * conditional sections are included only when their trigger fires
  * proactivity-level descriptions show only the current level
  * the composed prompt is meaningfully shorter than the legacy monolith
    on a typical chat-only turn (the whole point of the refactor)
"""
import pytest

from src.api import loki_planner as lp
from src.api.intent import classify as classify_intent
from src.api.loki_planner import (
    CORE_PROMPT,
    WRITER_GUIDANCE,
    BUILD_GUIDANCE,
    SCHEDULE_GUIDANCE,
    REFLECTIONS_HINT,
    PACKAGES_HINT,
    PROACTIVITY_LABELS,
    PROACTIVITY_BEHAVIORS,
    _compose_prompt,
)


# Local shims for the legacy detectors that this file's TestProseDetection
# / TestBuildDetection / TestTemporalDetection classes still reference.
# The detectors moved to src.api.intent in the consolidation refactor;
# the test bodies stay readable via these one-liners.

def _wants_writer(prompt: str) -> bool:
    return classify_intent(prompt).has_writer_verb


def _wants_build(prompt: str) -> bool:
    return classify_intent(prompt).planner_wants_build


def _wants_schedule(prompt: str) -> bool:
    return classify_intent(prompt).has_schedule_phrase


# ─── Trigger detectors ──────────────────────────────────────────────────────

class TestProseDetection:
    @pytest.mark.parametrize("msg", [
        "draft an op-ed about Loki",
        "write a release note for v3",
        "compose an email to the team",
        "rewrite the README",
        "produce an article on memory",
        "publish a post tonight",
    ])
    def test_prose_intent_detected(self, msg):
        assert _wants_writer(msg)

    @pytest.mark.parametrize("msg", [
        "build me a script that summarizes PDFs",
        "what's in src/api/loki_planner.py",
        "how does the planner work",
        "yes",
        "check email",
    ])
    def test_no_false_positive_for_non_prose(self, msg):
        assert not _wants_writer(msg)


class TestBuildDetection:
    @pytest.mark.parametrize("msg", [
        "build a hello world app",
        "create a script that prints numbers",
        "produce a PDF report",
        "generate a dashboard",
        "make it so",
        "yes",
        "go ahead",
        "let's go",
        "you decide",
        "proceed",
    ])
    def test_build_or_affirmation_detected(self, msg):
        assert _wants_build(msg)

    @pytest.mark.parametrize("msg", [
        "what does this file do",
        "show me the planner",
        "tell me about Loki",
        "draft an article",  # prose, not build
    ])
    def test_no_false_positive_for_non_build(self, msg):
        assert not _wants_build(msg)


class TestTemporalDetection:
    @pytest.mark.parametrize("msg", [
        "every morning at 8 summarize my inbox",
        "tomorrow at 9 start working on X",
        "check my email every 15 minutes",
        "remind me at 3pm to call Alex",
        "in 5 minutes ping me",
        "@daily run the report",
        "schedule a daily digest",
        "let me know when the build goes green",
    ])
    def test_temporal_intent_detected(self, msg):
        assert _wants_schedule(msg)

    @pytest.mark.parametrize("msg", [
        "build a hello world",
        "what's in this file",
        "send an email now",
    ])
    def test_no_false_positive_for_non_temporal(self, msg):
        assert not _wants_schedule(msg)


# ─── Section inclusion in composed prompt ───────────────────────────────────

def test_core_always_present_at_every_level():
    for level in (0, 1, 2, 3):
        prompt = _compose_prompt("hello", "no prior context.", proactivity=level)
        assert "You are Loki" in prompt
        assert "Available agents" in prompt
        assert "Lookups (read-only project inspection" in prompt
        assert PROACTIVITY_LABELS[level] in prompt
        # Behavior for the CURRENT level should be present.
        assert PROACTIVITY_BEHAVIORS[level][:40] in prompt
        # Behaviors for OTHER levels should NOT leak in.
        for other in (0, 1, 2, 3):
            if other == level:
                continue
            assert PROACTIVITY_BEHAVIORS[other][:40] not in prompt


def test_chat_only_message_omits_all_optional_sections():
    prompt = _compose_prompt("hi how are you", "no prior context.", proactivity=1)
    assert WRITER_GUIDANCE not in prompt
    assert BUILD_GUIDANCE not in prompt
    assert SCHEDULE_GUIDANCE not in prompt
    assert REFLECTIONS_HINT not in prompt
    assert PACKAGES_HINT not in prompt


def test_prose_request_includes_writer_only():
    prompt = _compose_prompt("draft an op-ed about memory", "ctx", proactivity=1)
    assert WRITER_GUIDANCE in prompt
    assert SCHEDULE_GUIDANCE not in prompt


def test_build_request_includes_build_only():
    prompt = _compose_prompt("build a hello world app", "ctx", proactivity=1)
    assert BUILD_GUIDANCE in prompt
    assert WRITER_GUIDANCE not in prompt
    assert SCHEDULE_GUIDANCE not in prompt


def test_temporal_request_includes_schedule_only():
    prompt = _compose_prompt(
        "every morning at 8 summarize my inbox", "ctx", proactivity=1)
    assert SCHEDULE_GUIDANCE in prompt
    assert BUILD_GUIDANCE not in prompt
    assert WRITER_GUIDANCE not in prompt


def test_affirmation_includes_build_guidance():
    """'yes' / 'go ahead' typically confirm a pending build — include
    BUILD_GUIDANCE so the LLM knows to flip run_pipeline=true."""
    prompt = _compose_prompt("yes", "ctx", proactivity=1)
    assert BUILD_GUIDANCE in prompt


def test_packages_hint_only_with_build_intent():
    ctx = "Available Python packages: requests, pandas"
    # No build verb → packages hint should NOT appear (it's only useful
    # when the LLM is about to propose a build).
    plain = _compose_prompt("hello", ctx, proactivity=1)
    assert PACKAGES_HINT not in plain
    # With build verb → packages hint appears.
    build = _compose_prompt("build me a script", ctx, proactivity=1)
    assert PACKAGES_HINT in build


def test_reflections_hint_appears_when_context_has_them():
    ctx_with = "Active reflections: PDF generation has failed 3 times"
    ctx_without = "no prior context."
    assert REFLECTIONS_HINT in _compose_prompt("hi", ctx_with, proactivity=1)
    assert REFLECTIONS_HINT not in _compose_prompt("hi", ctx_without, proactivity=1)


def test_combined_prose_and_temporal():
    prompt = _compose_prompt(
        "every morning draft an op-ed about yesterday's news",
        "ctx", proactivity=1)
    assert WRITER_GUIDANCE in prompt
    assert SCHEDULE_GUIDANCE in prompt


# ─── Token economy — the whole point of the refactor ───────────────────────

def test_chat_prompt_meaningfully_shorter_than_full_kitchen_sink():
    """The composer must save tokens on chat-only turns: the L1 model
    gets confused by long irrelevant sections."""
    chat_prompt = _compose_prompt("hi", "no prior context.", proactivity=1)
    full_prompt = (
        CORE_PROMPT.format(
            proactivity=1,
            proactivity_label=PROACTIVITY_LABELS[1],
            proactivity_behavior=PROACTIVITY_BEHAVIORS[1],
            context="no prior context.",
            MAX_LOOKUP_ROUNDS=lp.MAX_LOOKUP_ROUNDS,
        )
        + "\n\n" + WRITER_GUIDANCE
        + "\n\n" + BUILD_GUIDANCE
        + "\n\n" + SCHEDULE_GUIDANCE
        + "\n\n" + PACKAGES_HINT
        + "\n\n" + REFLECTIONS_HINT
    )
    # Chat-only must be at least 30% shorter than the kitchen-sink version.
    assert len(chat_prompt) < 0.7 * len(full_prompt)
