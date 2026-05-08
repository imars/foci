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
    OWN_WORK_INQUIRY_GUIDANCE,
    BUILD_GUIDANCE,
    EDIT_GUIDANCE,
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


def _is_about_existing_prose(prompt: str) -> bool:
    return classify_intent(prompt).is_about_existing_prose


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

    @pytest.mark.parametrize("msg", [
        # Status questions about existing prose work — these read like
        # writer prompts to a naive regex but the user is asking ABOUT
        # output, not requesting new output. Regression cases from
        # session c9553c93 (2026-05-04).
        "Hello Loki. How are the articles you're publishing coming along?",
        "How's the writing going?",
        "What's the progress on those op-eds?",
        "Update me on the dispatches you've been writing.",
        # Show / list / read / which — inspect existing
        "Can you show me your most recent article?",
        "List your op-eds from this week.",
        "Show me the latest dispatch.",
        "What did you publish today?",
        "Which articles came out this morning?",
        "Read me the most recent post.",
    ])
    def test_status_or_show_about_prose_does_not_trigger_writer(self, msg):
        # is_about_existing_prose fires for these — that's the atomic
        # signal _compose_prompt routes on to inject
        # OWN_WORK_INQUIRY_GUIDANCE *instead of* WRITER_GUIDANCE
        # (TestOwnWorkInquiryComposition below verifies the composition
        # outcome). has_writer_verb is intentionally policy-free so it
        # may also be True here — the routing decision lives in
        # _compose_prompt.
        assert _is_about_existing_prose(msg), (
            f"is_about_existing_prose missed: {msg!r}")


class TestOwnWorkInquiryComposition:
    """When the user asks about existing prose, the prompt must include
    OWN_WORK_INQUIRY_GUIDANCE (with paths to loki-site/articles/news/)
    and must NOT include WRITER_GUIDANCE — otherwise the LLM dispatches
    a writer task and invents a fictional in-progress draft."""

    @pytest.mark.parametrize("msg", [
        "How are the articles you're publishing coming along?",
        "Can you show me your most recent article?",
        "What did you publish today?",
        "How's the writing going?",
    ])
    def test_routes_to_own_work_inquiry_not_writer(self, msg):
        prompt = _compose_prompt(msg, "ctx", proactivity=1)
        assert OWN_WORK_INQUIRY_GUIDANCE in prompt, (
            f"OWN_WORK_INQUIRY_GUIDANCE missing for: {msg!r}")
        assert WRITER_GUIDANCE not in prompt, (
            f"WRITER_GUIDANCE leaked into own-work-inquiry for: {msg!r}")
        # Sanity: the guidance must reference the pre-injected context
        # block so the LLM knows where to look.
        assert "Your published articles" in prompt

    @pytest.mark.parametrize("msg", [
        # Genuine writer prompts — own-work-inquiry must not hijack these.
        "draft an op-ed about Loki",
        "write a release note for v3",
        "publish a post tonight about the launch",
        "compose an article on the planner refactor",
    ])
    def test_genuine_write_requests_still_route_to_writer(self, msg):
        prompt = _compose_prompt(msg, "ctx", proactivity=1)
        assert WRITER_GUIDANCE in prompt, (
            f"WRITER_GUIDANCE missing for genuine write request: {msg!r}")
        assert OWN_WORK_INQUIRY_GUIDANCE not in prompt, (
            f"OWN_WORK_INQUIRY_GUIDANCE wrongly fired for: {msg!r}")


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
    assert EDIT_GUIDANCE not in prompt
    assert REFLECTIONS_HINT not in prompt
    assert PACKAGES_HINT not in prompt


def test_edit_request_includes_edit_guidance():
    """An iterative/fix-type request must inject EDIT_GUIDANCE."""
    for msg in (
        "fix the typo in src/foo.py",
        "update the MAX_READ_LINES constant",
        "refactor the loop in loki_tools.py",
        "change the default to 500",
    ):
        prompt = _compose_prompt(msg, "ctx", proactivity=1)
        assert EDIT_GUIDANCE in prompt, f"EDIT_GUIDANCE missing for: {msg!r}"


def test_pure_chat_does_not_include_edit_guidance():
    """Non-edit messages must not inject EDIT_GUIDANCE."""
    for msg in ("hi loki", "what does loki_planner.py do", "tell me about the planner"):
        prompt = _compose_prompt(msg, "ctx", proactivity=1)
        assert EDIT_GUIDANCE not in prompt, f"EDIT_GUIDANCE wrongly present for: {msg!r}"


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


# ─── Pre-injected recent-articles block (live filesystem) ───────────────────

class TestRecentPublishedArticlesBlock:
    """The own-work-inquiry context block must read from disk and surface
    real filenames + headlines — without it, the L1 LLM ignores the
    'go look first' guidance and fabricates filenames (regression from
    session c9553c93, 2026-05-04)."""

    def test_block_reads_real_filesystem(self):
        block = lp._recent_published_articles_block()
        # In the actual repo there are 39 articles; the block lists the 5
        # most recent. If the directory ever empties out the block goes
        # away entirely (returns ""). Assert on the live-state shape.
        assert "Your published articles" in block
        assert "loki-site/articles/news/" in block
        # Filenames are date-prefixed YYYY-MM-DD-slug.md.
        import re as _re
        date_prefixed = _re.findall(
            r"loki-site/articles/news/\d{4}-\d{2}-\d{2}-[\w-]+\.md", block)
        assert len(date_prefixed) >= 1, (
            f"expected at least one real article filename, got block:\n"
            f"{block}")
        # The "do not invent" warning must be in the block, not just in
        # the planner-side guidance — pre-inject + warn-at-source is
        # the proven shape from `last_build`.
        assert "Do NOT invent" in block

    def test_block_respects_limit_zero(self):
        # Used by tests + a defensive off-switch if the block ever
        # becomes harmful: limit=0 disables it entirely.
        assert lp._recent_published_articles_block(limit=0) == ""

    def test_block_surfaces_in_context_when_inquiry_fires(self):
        # _build_context with own_work_inquiry=True should include the
        # block; without it, the block must NOT appear (irrelevant noise
        # on non-prose-status turns).
        ctx_on = lp._build_context(
            conversation_history=[], notes=[], deferred=[],
            own_work_inquiry=True)
        ctx_off = lp._build_context(
            conversation_history=[], notes=[], deferred=[],
            own_work_inquiry=False)
        assert "Your published articles" in ctx_on
        assert "Your published articles" not in ctx_off

    def test_extract_first_headline_handles_yaml_frontmatter(self, tmp_path):
        # Frontmatter (--- ... ---) must be skipped, then the first H1
        # headline returned.
        p = tmp_path / "test.md"
        p.write_text(
            "---\ntitle: Frontmatter Title\ndate: 2026-05-04\n---\n"
            "\n# Real Headline\n\nFirst paragraph body.\n",
            encoding="utf-8")
        assert lp._extract_first_headline(p) == "Real Headline"

    def test_extract_first_headline_falls_back_to_first_prose_line(
            self, tmp_path):
        p = tmp_path / "no-h1.md"
        p.write_text("\n\nJust an ordinary first line.\nMore body.\n",
                     encoding="utf-8")
        assert lp._extract_first_headline(p) == "Just an ordinary first line."

    def test_extract_first_headline_returns_empty_on_missing_file(
            self, tmp_path):
        assert lp._extract_first_headline(tmp_path / "nope.md") == ""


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
    # Chat-only must be meaningfully shorter than the kitchen-sink
    # version — at least 25% smaller. Threshold loosened from 0.70 to
    # 0.75 in 2026-05-07 to make room for the no-HTML / no-fabricated-
    # URL output rules in CORE_PROMPT (PR for session 93e8c85d). Those
    # rules apply to every reply, so they belong in CORE; growing CORE
    # bloats both chat-only AND kitchen-sink by the same amount, which
    # narrows the ratio mechanically. 0.75 still represents a clear
    # token saving on chat-only turns.
    assert len(chat_prompt) < 0.75 * len(full_prompt)
