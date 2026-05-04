"""Tests for runtime_wrapper observability hooks.

Currently scoped to the L1 intent-classifier disagreement logger
(Mechanism 1 of the L1 self-improvement plan; see
``feedback_intent_classification_living_artifact.md``):

When the runtime regex's ``_wants_build`` verdict differs from the
planner LLM's raw ``run_pipeline`` choice, the runtime emits a
``regex_intent_disagreement`` AgentSignal carrying both verdicts and a
14-field atomic intent breakdown. The accumulated signals feed the
regex-tightening process — same shape as the ARC self-sustainment loop.

The chat path must NEVER be broken by an observability failure, so the
emitter wraps the signal-bus call in try/except. These tests pin both
the emission contract and the failure-isolation invariant.
"""
from typing import List

import pytest

from src.api.runtime_wrapper import (
    _emit_regex_intent_disagreement,
    _intent_signals_breakdown,
)
from src.runtime.signal_bus import get_signal_bus


# ── Helpers ────────────────────────────────────────────────────────────────

EXPECTED_INTENT_FIELDS = (
    "has_writer_verb",
    "has_build_phrase",
    "has_build_keyword",
    "has_iterative_keyword",
    "has_affirmation",
    "has_schedule_phrase",
    "has_audit_phrase",
    "has_diagnostic_phrase",
    "has_notification_phrase",
    "is_lone_greeting",
    "is_polite_imperative",
    "is_discussion_question",
    "is_suggestion_seeking",
    "is_vague_target",
    # Added in PR #501 — own-work-inquiry detection (session c9553c93
    # regression) is part of the same atomic-intent surface, so the
    # disagreement breakdown carries it for triage too.
    "is_about_existing_prose",
)


def _new_signals_after(prev_count: int):
    return get_signal_bus().get_signals()[prev_count:]


# ── Disagreement signal — emission contract ────────────────────────────────

def test_disagreement_signal_emitted_when_verdicts_differ():
    """Regex says True (would force_dispatch), LLM says False — must emit."""
    bus = get_signal_bus()
    before = len(bus.get_signals())
    prompt = "build me a tetris clone"
    _emit_regex_intent_disagreement(
        prompt=prompt,
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=False,
    )
    new = _new_signals_after(before)
    disagreements = [
        s for s in new if s.signal_type == "regex_intent_disagreement"
    ]
    assert len(disagreements) == 1, (
        f"expected 1 regex_intent_disagreement signal, got {len(disagreements)}"
    )
    sig = disagreements[0]
    assert sig.severity == "low"
    assert sig.source_agent == "loki"
    assert "regex=True" in sig.title and "llm=False" in sig.title
    assert sig.context["regex_verdict"] is True
    assert sig.context["llm_verdict"] is False
    assert sig.context["prompt"] == prompt
    assert sig.context["has_prior_build"] is False


def test_disagreement_signal_emitted_in_other_direction_too():
    """Regex says False (would NOT fire), LLM says True — also emits.

    Both directions are equally valuable: regex over-fires AND under-fires
    are signals that the regex needs tightening or loosening.
    """
    bus = get_signal_bus()
    before = len(bus.get_signals())
    prompt = "make something cool"  # vague target — _wants_build returns False
    _emit_regex_intent_disagreement(
        prompt=prompt,
        has_prior_build=False,
        regex_verdict=False,
        llm_verdict=True,
    )
    new = _new_signals_after(before)
    disagreements = [
        s for s in new if s.signal_type == "regex_intent_disagreement"
    ]
    assert len(disagreements) == 1
    sig = disagreements[0]
    assert "regex=False" in sig.title and "llm=True" in sig.title
    assert sig.context["regex_verdict"] is False
    assert sig.context["llm_verdict"] is True


def test_no_signal_when_verdicts_agree():
    """No signal when both verdicts match — observability should stay quiet
    on the happy path so the eventual triage list isn't drowned in noise."""
    bus = get_signal_bus()
    before = len(bus.get_signals())
    # Both True
    _emit_regex_intent_disagreement(
        prompt="build me a tetris clone",
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=True,
    )
    # Both False
    _emit_regex_intent_disagreement(
        prompt="hi loki",
        has_prior_build=False,
        regex_verdict=False,
        llm_verdict=False,
    )
    new = _new_signals_after(before)
    disagreements = [
        s for s in new if s.signal_type == "regex_intent_disagreement"
    ]
    assert disagreements == [], (
        f"expected no disagreement signals when verdicts agree, got "
        f"{[s.title for s in disagreements]}"
    )


def test_no_signal_when_llm_verdict_unknown():
    """`None` llm_verdict (synthetic plan with no parsed raw choice) is
    "unknown", not a disagreement — must NOT emit."""
    bus = get_signal_bus()
    before = len(bus.get_signals())
    _emit_regex_intent_disagreement(
        prompt="build me a tetris clone",
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=None,
    )
    new = _new_signals_after(before)
    disagreements = [
        s for s in new if s.signal_type == "regex_intent_disagreement"
    ]
    assert disagreements == []


# ── Failure-isolation invariant ────────────────────────────────────────────

def test_signal_emit_failure_does_not_break_chat(monkeypatch, capsys):
    """If the signal bus raises, the helper must swallow it. The chat
    path runs this helper inside ``run_task``; an unhandled exception
    here would propagate up and break user replies."""
    import src.api.runtime_wrapper as rw

    def _boom():
        raise RuntimeError("simulated signal-bus failure")

    # Patch the import path the helper actually uses (the helper imports
    # `get_signal_bus` lazily from `src.runtime.signal_bus`).
    monkeypatch.setattr(
        "src.runtime.signal_bus.get_signal_bus", _boom, raising=True)

    # Must not raise — invariant under test
    rw._emit_regex_intent_disagreement(
        prompt="build me a tetris clone",
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=False,
    )
    # And it should print a warning so we can grep for it in production
    out = capsys.readouterr().out
    assert "regex/LLM disagreement signal emit failed" in out


# ── Payload completeness ───────────────────────────────────────────────────

def test_signal_payload_includes_full_intent_breakdown():
    """The 14 atomic intent fields must all appear in
    `context.intent_signals` regardless of the prompt — downstream
    consumers (triage, regex-tightening) slice on these fields, so a
    missing key would silently drop coverage."""
    bus = get_signal_bus()
    before = len(bus.get_signals())
    _emit_regex_intent_disagreement(
        prompt="build me a tetris clone",
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=False,
    )
    sig = next(
        s for s in _new_signals_after(before)
        if s.signal_type == "regex_intent_disagreement"
    )
    intent = sig.context["intent_signals"]
    for field in EXPECTED_INTENT_FIELDS:
        assert field in intent, (
            f"intent_signals missing {field!r}; got keys={sorted(intent.keys())}"
        )
    # Every value is a bool — downstream consumers must be able to count
    # truthy fields without first coercing types.
    for k, v in intent.items():
        assert isinstance(v, bool), f"{k}={v!r} should be a bool"


# ── Intent breakdown — feature-detector mapping ────────────────────────────

def test_intent_breakdown_concrete_build_request():
    """A canonical concrete build request lights up build keyword + phrase
    AND nothing else that contradicts the intent."""
    fields = _intent_signals_breakdown(
        "build me a tetris clone")
    assert fields["has_build_keyword"] is True
    assert fields["has_build_phrase"] is True
    assert fields["is_lone_greeting"] is False
    assert fields["is_suggestion_seeking"] is False
    assert fields["is_vague_target"] is False
    assert fields["is_discussion_question"] is False


def test_intent_breakdown_lone_greeting():
    """A bare greeting with no concrete target lights `is_lone_greeting`
    and nothing else load-bearing."""
    fields = _intent_signals_breakdown("hi loki")
    assert fields["is_lone_greeting"] is True
    assert fields["has_build_keyword"] is False
    assert fields["is_polite_imperative"] is False


def test_intent_breakdown_suggestion_seeking():
    """The canonical 'what's a fun X?' opener trips the suggestion
    detector — the regex's primary false-positive defence."""
    fields = _intent_signals_breakdown(
        "what's a fun web app to build?")
    assert fields["is_suggestion_seeking"] is True
    # Build keyword is present (the substring "app" / "build" matches)
    # but the suggestion detector is what blocks the build verdict in
    # the runtime regex.
    assert fields["has_build_keyword"] is True


def test_intent_breakdown_polite_imperative_build():
    fields = _intent_signals_breakdown(
        "can you build me a tetris clone?")
    assert fields["is_polite_imperative"] is True
    assert fields["is_discussion_question"] is False


def test_intent_breakdown_discussion_question():
    fields = _intent_signals_breakdown(
        "Let's build a todo app. Before we start, what features should v1 have?")
    assert fields["is_discussion_question"] is True


def test_intent_breakdown_writer_request():
    fields = _intent_signals_breakdown(
        "draft a short op-ed about climate policy")
    assert fields["has_writer_verb"] is True


def test_intent_breakdown_schedule_phrase():
    fields = _intent_signals_breakdown(
        "every morning at 9am, run the daily build")
    assert fields["has_schedule_phrase"] is True


def test_intent_breakdown_notification_phrase():
    # ``has_notification_phrase`` matches the listener pattern "tell me
    # when X happens" used by the runtime to veto false-positive build
    # dispatch (the build-keyword "deploy" appears as a noun in the
    # notification target, not a verb the user is directing). It does
    # NOT match active-reminder phrasings like "remind me to do X" —
    # those are schedule intent, captured by ``has_schedule_phrase``.
    fields = _intent_signals_breakdown(
        "let me know when the deploy goes green")
    assert fields["has_notification_phrase"] is True


def test_intent_breakdown_audit_phrase():
    fields = _intent_signals_breakdown(
        "audit the recent researcher reports")
    assert fields["has_audit_phrase"] is True


def test_intent_breakdown_diagnostic_phrase():
    fields = _intent_signals_breakdown(
        "what's the system health right now?")
    assert fields["has_diagnostic_phrase"] is True


def test_intent_breakdown_affirmation():
    fields = _intent_signals_breakdown(
        "yes")
    assert fields["has_affirmation"] is True


def test_intent_breakdown_iterative_keyword():
    fields = _intent_signals_breakdown(
        "fix the bug in the login form")
    assert fields["has_iterative_keyword"] is True


def test_intent_breakdown_vague_target():
    fields = _intent_signals_breakdown(
        "make something fun")
    assert fields["is_vague_target"] is True


def test_intent_breakdown_handles_empty_and_none():
    """Helper must be defensive against the degenerate inputs that can
    reach it through the chat path — observability never blocks chat."""
    for prompt in ("", "   ", None):
        fields = _intent_signals_breakdown(prompt)
        assert set(fields.keys()) == set(EXPECTED_INTENT_FIELDS)
        for v in fields.values():
            assert v is False


# ── _llm_run_pipeline_raw populated by _parse_plan ─────────────────────────

def test_parse_plan_captures_llm_raw_run_pipeline_true():
    from src.api.loki_planner import _parse_plan
    plan = _parse_plan(
        '{"reply": "ok", "actions": [], "run_pipeline": true}'
    )
    assert plan.run_pipeline is True
    assert plan._llm_run_pipeline_raw is True


def test_parse_plan_captures_llm_raw_run_pipeline_false():
    from src.api.loki_planner import _parse_plan
    plan = _parse_plan(
        '{"reply": "hi", "actions": [], "run_pipeline": false}'
    )
    assert plan.run_pipeline is False
    assert plan._llm_run_pipeline_raw is False


def test_parse_plan_captures_llm_raw_from_broken_json():
    """The fallback regex extractor must also pin the raw choice so the
    disagreement logger gets coverage even on malformed planner output."""
    from src.api.loki_planner import _parse_plan
    # Broken JSON — unterminated `actions` array — but `reply` and
    # `run_pipeline` are still extractable via the regex fallback.
    plan = _parse_plan(
        '{"reply": "ok", "actions": [{"agent": "coder", "task": "x"'
        ', "run_pipeline": true'
    )
    assert plan._llm_run_pipeline_raw is True


def test_parse_plan_default_llm_raw_is_none_for_synthetic_plan():
    """A LokiActionPlan constructed directly (not via _parse_plan) has
    `_llm_run_pipeline_raw=None`, which the disagreement logger treats
    as 'unknown' and skips — preventing false signals on synthetic
    plans (gate-fired short-circuits, test fixtures)."""
    from src.api.loki_planner import LokiActionPlan
    p = LokiActionPlan(reply="hi", run_pipeline=False)
    assert p._llm_run_pipeline_raw is None


# ── Signal payload bounded — prompt cap ────────────────────────────────────

def test_disagreement_signal_caps_oversized_prompt():
    """Long prompts must be truncated in the signal context so the
    in-memory signal bus stays bounded under prolonged disagreement
    traffic. Triage gets a 2000-char prefix; the truncation flag tells
    consumers the original was longer."""
    import src.api.runtime_wrapper as rw
    bus = get_signal_bus()
    before = len(bus.get_signals())
    huge = "build " + ("x" * 10_000)
    rw._emit_regex_intent_disagreement(
        prompt=huge,
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=False,
    )
    sig = next(
        s for s in _new_signals_after(before)
        if s.signal_type == "regex_intent_disagreement"
    )
    cap = rw._DISAGREEMENT_PROMPT_CAP
    assert len(sig.context["prompt"]) == cap
    assert sig.context["prompt_truncated"] is True
    # Atomic intent breakdown still derives from the original (uncapped)
    # prompt — caller passes `prompt`, not the stored slice.
    assert sig.context["intent_signals"]["has_build_keyword"] is True
    # Description carries the truncation marker so a human reading the
    # raw signal knows they're seeing a prefix.
    assert "[truncated]" in sig.description


def test_disagreement_signal_short_prompt_not_marked_truncated():
    """Sanity: prompts under the cap don't get the truncation flag."""
    bus = get_signal_bus()
    before = len(bus.get_signals())
    _emit_regex_intent_disagreement(
        prompt="build me a tetris clone",
        has_prior_build=False,
        regex_verdict=True,
        llm_verdict=False,
    )
    sig = next(
        s for s in _new_signals_after(before)
        if s.signal_type == "regex_intent_disagreement"
    )
    assert sig.context["prompt_truncated"] is False
    assert "[truncated]" not in sig.description


# ── Static call-site wiring ────────────────────────────────────────────────

def test_runtime_wrapper_invokes_disagreement_emitter_in_chat_path():
    """Pin the call-site so a future refactor that drops the wiring can't
    silently disable the L1 disagreement-logger observability.

    Helper-level tests cover the contract; this test covers the
    integration boundary — that the helper is actually called from the
    chat-path code that runs every turn. A grep is intentional: the
    full async run_task chain is heavy to mock, and the only invariant
    we need to pin is "the call site exists."
    """
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src" / "api" / "runtime_wrapper.py"
    text = src.read_text()
    # Search for the call AND that it's called with the
    # `_llm_run_pipeline_raw` (the field whose presence is the entire
    # point of the wiring). A bare `_emit_regex_intent_disagreement(`
    # call could otherwise be a leftover stub that never sees the
    # planner's verdict.
    assert "_emit_regex_intent_disagreement(" in text, (
        "L1 disagreement-logger call site is missing from "
        "runtime_wrapper.py — the chat path must invoke "
        "_emit_regex_intent_disagreement once per turn."
    )
    assert "_llm_run_pipeline_raw" in text, (
        "L1 disagreement-logger lost its connection to the planner's "
        "raw run_pipeline choice — the wiring is broken."
    )
