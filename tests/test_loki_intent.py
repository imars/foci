"""Direct tests for ``src.api.intent`` — the consolidated intent classifier.

The L1 intent corpus at ``test_loki_l1_intent_corpus.py`` is the
end-to-end behavior contract: every regex / signal / predicate change
must keep that matrix green. THIS file complements it with two layers
of tighter coverage:

  1. **Atomic-signal unit tests** — each :class:`IntentResult` field
     gets explicit positive + negative cases. Catches drift in a single
     regex without needing to run the full corpus.

  2. **Parity tests** — every row in the L1 intent corpus is replayed
     through ``intent.classify()``, and the resulting predicates
     (``planner_wants_build``, ``runtime_wants_build``) are compared
     against the legacy detectors that ``loki_planner._wants_build``
     and ``runtime_wrapper._wants_build`` exposed pre-consolidation.
     Migration commit (commit 2) deletes those legacy entry points;
     these tests prove the new API is a behavior superset before that
     deletion lands.
"""
from __future__ import annotations

import pytest

import time

from src.api.intent import (
    LLM_DISPATCH_PROMPT,
    _is_ambiguous,
    _parse_dispatch_response,
    escalate_runtime_wants_build,
    AFFIRMATION_PHRASES,
    IntentResult,
    classify,
)


# ──────────────────────────────────────────────────────────────────────────
# Atomic-signal unit tests
# ──────────────────────────────────────────────────────────────────────────


class TestEmptyInput:
    @pytest.mark.parametrize("prompt", ["", "   ", "\n\t  "])
    def test_empty_or_whitespace_yields_all_false(self, prompt):
        r = classify(prompt)
        assert not r.has_writer_verb
        assert not r.has_build_phrase
        assert not r.has_build_keyword
        assert not r.has_iterative_keyword
        assert not r.has_affirmation
        assert not r.has_schedule_phrase
        assert not r.has_audit_phrase
        assert not r.has_diagnostic_phrase
        assert not r.has_notification_phrase
        assert not r.is_lone_greeting
        assert not r.is_polite_imperative
        assert not r.is_discussion_question
        assert not r.is_suggestion_seeking
        assert not r.is_vague_target
        assert not r.planner_wants_build
        assert not r.runtime_wants_build()


class TestWriterVerb:
    @pytest.mark.parametrize("prompt", [
        "draft an op-ed",
        "write a release note",
        "compose an email",
        "rewrite the README",
        "publish a blog post",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_writer_verb is True

    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "yes",
        "audit recent reports",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_writer_verb is False


class TestBuildKeyword:
    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "create a todo app",
        "make a CRM",
        "generate a PDF",
        "produce a habit tracker",
        "write a python script",   # 'write' IS in the strict keyword set
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_build_keyword is True

    @pytest.mark.parametrize("prompt", [
        # Word-boundary regex must NOT match these (the substring bugs
        # PR #492 fixed — write inside writer/rewrite, etc.):
        "rewrite the README",
        "audit the writer drafts",
        # Bare affirmation — separate signal:
        "yes",
        "go ahead",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_build_keyword is False


class TestBuildPhrase:
    """The broader planner-side regex includes affirmation-shaped phrases
    and verbs (``begin``, ``start``, ``continue``) absent from the
    runtime keyword set."""

    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "produce a report",
        "do it",
        "go ahead",
        "make it so",
        "start working on X",   # 'start' is in the broader set
        "you decide",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_build_phrase is True

    @pytest.mark.parametrize("prompt", [
        "hi",
        "tell me a joke",
        "audit recent reports",
        # 'write' is in runtime _BUILD_KEYWORD_RE but NOT in the broader
        # planner _BUILD_PHRASE_RE — preserved divergence per PR #492.
        "write a release note",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_build_phrase is False


class TestIterativeKeyword:
    @pytest.mark.parametrize("prompt", [
        "fix the bug",
        "add a dark mode toggle",
        "update the api",
        "refactor the module",
        "remove dead code",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_iterative_keyword is True

    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_iterative_keyword is False


class TestAffirmation:
    @pytest.mark.parametrize("prompt", [
        "yes", "yep", "ok", "okay", "sure", "go", "do it",
        "let's go", "proceed", "make it so",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_affirmation is True

    @pytest.mark.parametrize("prompt", [
        # Affirmation regex is anchored — must be the WHOLE prompt.
        "yes please build it",
        "build a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_affirmation is False


class TestSchedulePhrase:
    @pytest.mark.parametrize("prompt", [
        "every morning at 8 summarize my inbox",
        "tomorrow at 9 start",
        "every 15 minutes",
        "remind me at 3pm",
        "in 5 minutes ping me",
        "@daily run the report",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_schedule_phrase is True

    @pytest.mark.parametrize("prompt", [
        "build a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_schedule_phrase is False


class TestAuditPhrase:
    @pytest.mark.parametrize("prompt", [
        "audit recent reports",
        "scan reports for drift",
        "are these reports hallucinated",
        "is this report stale",
        "what did the researcher produce last time",
        # Temporal-past phrasings — added with the
        # polite-disc-004 benchmark gap fix. "Will you generate a
        # report on yesterday's runs?" must register as audit so the
        # runtime audit veto fires instead of a build dispatch.
        "will you generate a report on yesterday's runs?",
        "summarize today's outputs",
        "what did last night's builds emit",
        "this morning's reports look off",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_audit_phrase is True

    @pytest.mark.parametrize("prompt", [
        # The 2026-04-29 valhalla.md tightening: bare verbs alone don't
        # trigger audit anymore.
        "look at docs/design/valhalla.md",
        "check the README",
        "examine the bug",
        "review this PR",
        "build a tetris clone",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_audit_phrase is False


class TestDiagnosticPhrase:
    @pytest.mark.parametrize("prompt", [
        "system health check",
        "show me the metrics",     # plural fix from PR #492
        "show me the reflections",  # plural sibling
        "any active monitors",      # plural sibling
        "what went wrong",
        "debug this",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_diagnostic_phrase is True

    @pytest.mark.parametrize("prompt", [
        "build a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_diagnostic_phrase is False


class TestNotificationPhrase:
    @pytest.mark.parametrize("prompt", [
        "let me know when the build goes green",
        "page me if the build fails",
        "ping us when production is green",
        "tell me when X is done",
        "alert me once Y completes",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).has_notification_phrase is True

    @pytest.mark.parametrize("prompt", [
        # Negative coverage from the corpus: `send` is intentionally
        # NOT in the alternation.
        "send me an email about the build outcome",
        "build a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).has_notification_phrase is False


class TestLoneGreeting:
    @pytest.mark.parametrize("prompt", [
        "hi",
        "hello",
        "hey loki",
        "good morning",
        "hey there, how are you doing",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_lone_greeting is True

    @pytest.mark.parametrize("prompt", [
        # Greeting + concrete target → NOT a lone greeting.
        "hey, build me a tetris clone",
        "hi loki, please create a todo list app",
        # No greeting at all.
        "build a tetris clone",
        "tell me a joke",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).is_lone_greeting is False


class TestPoliteImperative:
    @pytest.mark.parametrize("prompt", [
        "can you build me a tetris clone?",
        "could you create a todo app?",
        "would you make a snake game?",
        "will you generate a markdown report?",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_polite_imperative is True

    @pytest.mark.parametrize("prompt", [
        # Discussion-shape, not polite imperative.
        "what features should v1 have?",
        "should we include a dark mode toggle?",
        # Imperative but not polite (no can/could/will/would).
        "build me a tetris clone",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).is_polite_imperative is False


class TestDiscussionQuestion:
    @pytest.mark.parametrize("prompt", [
        "what features should v1 have?",
        "should we include a dark mode toggle?",
        "how about we use Preact instead of React?",
        ("Good ideas. Let's actually build a pomodoro timer with a "
         "task list. Before we start, what features would you put "
         "in v1 vs leave for later?"),
        # "but first" deferral phrase — added with the discuss-003
        # benchmark gap fix. Build verb + "but first" + "?" reads as
        # "directing a build, but defer until the question is answered."
        "build a CRM for dentists, but first — should it have multi-tenant?",
        # Polite imperative + trailing scope question — added with
        # the polite-disc-002/003 benchmark gap fix. Polite imperative
        # in the LEADING clause no longer suppresses the discussion
        # gate; only a polite imperative in the LAST clause does.
        ("Could you build me a CRM, but first do you think we need "
         "user roles?"),
        "Would you make a habit tracker — what features should it have?",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_discussion_question is True

    @pytest.mark.parametrize("prompt", [
        # Polite imperatives in the LAST clause still suppress.
        "can you build me a tetris clone?",
        "could you create a todo app for me?",
        "would you make a snake game?",
        # Imperative builds.
        "build me a tetris clone",
        # Bare affirmations.
        "yes",
        "do it",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).is_discussion_question is False


class TestSuggestionSeeking:
    @pytest.mark.parametrize("prompt", [
        "what's a fun web app to build?",
        "what should I build today?",
        "got any ideas for an app?",
        "suggest something fun to build",
        # "give me ... ideas" / "gimme ... ideas" — added with
        # the suggest-001 benchmark gap fix. Imperative shape but
        # asking for brainstorming, not directing a build.
        "give me a few app ideas to build this weekend",
        "gimme some project ideas",
        "give us suggestions for the hackathon",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_suggestion_seeking is True

    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "yes",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).is_suggestion_seeking is False


class TestVagueTarget:
    @pytest.mark.parametrize("prompt", [
        "make something fun",
        "build whatever you think is best",
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_vague_target is True

    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "hi",
    ])
    def test_negative(self, prompt):
        assert classify(prompt).is_vague_target is False


# ──────────────────────────────────────────────────────────────────────────
# Computed predicate tests — planner_wants_build / runtime_wants_build
# ──────────────────────────────────────────────────────────────────────────


class TestPlannerWantsBuild:
    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "create a todo app",
        "yes",
        "go ahead",
        "make it so",
        "got any ideas for an app?",  # 'app' is in the broader regex
    ])
    def test_positive(self, prompt):
        assert classify(prompt).planner_wants_build is True

    @pytest.mark.parametrize("prompt", [
        "hi",
        "tell me a joke",
        "audit recent reports",
        "rewrite the README",  # 'write' not in broader planner regex
    ])
    def test_negative(self, prompt):
        assert classify(prompt).planner_wants_build is False


class TestRuntimeWantsBuild:
    @pytest.mark.parametrize("prompt", [
        "build me a tetris clone",
        "create a todo app",
        "make a CRM",
        "can you build me a tetris clone?",
    ])
    def test_positive_fresh(self, prompt):
        assert classify(prompt).runtime_wants_build() is True

    @pytest.mark.parametrize("prompt", [
        "yes",
        "Hi Loki — what's a fun web app to build today?",
        "make something fun",
        "what features should v1 have?",
        "audit the writer drafts",
        "let me know when the build goes green",
        "rewrite the README",
        "write a release note",  # prose-only veto
        "fix the bug",  # iterative — needs prior build
        # PR follow-up to #498: the five rows the hybrid heuristic
        # missed on the live benchmark. Each one is now caught by
        # widened atomic regexes — runtime_wants_build returns False
        # without any LLM escalation.
        "give me a few app ideas to build this weekend",  # suggest-001
        "build a CRM for dentists, but first — should it have multi-tenant?",  # discuss-003
        ("Could you build me a CRM, but first do you think we need "
         "user roles?"),  # polite-disc-002
        "Would you make a habit tracker — what features should it have?",  # polite-disc-003
        "Will you generate a report on yesterday's runs?",  # polite-disc-004
    ])
    def test_negative_fresh(self, prompt):
        assert classify(prompt).runtime_wants_build() is False

    @pytest.mark.parametrize("prompt", [
        "fix the bug",
        "add a dark mode toggle",
        "refactor the api module",
    ])
    def test_iterative_with_prior_build(self, prompt):
        assert classify(prompt).runtime_wants_build(has_prior_build=True) is True


# ──────────────────────────────────────────────────────────────────────────
# Module invariants
# ──────────────────────────────────────────────────────────────────────────
#
# The parity-with-legacy test that lived here in commit 1 (which compared
# new outputs against the soon-to-be-deleted legacy detectors) was
# removed at commit 2 — the legacy entry points no longer exist. The L1
# intent corpus at tests/test_loki_l1_intent_corpus.py is now the
# canonical end-to-end behavior contract; the unit tests above cover
# each atomic signal in isolation.


def test_affirmation_phrases_set_re_exported():
    """Q4 sign-off: AFFIRMATION_PHRASES moves to intent.py as the
    public source of truth. Sanity-check the set is non-empty and
    covers common forms."""
    assert "yes" in AFFIRMATION_PHRASES
    assert "do it" in AFFIRMATION_PHRASES
    assert "make it so" in AFFIRMATION_PHRASES
    # Frozen so callers can't mutate it.
    assert isinstance(AFFIRMATION_PHRASES, frozenset)


def test_intent_result_is_frozen():
    """Frozen dataclass — caller can't accidentally mutate a result."""
    r = classify("hi")
    with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
        r.has_build_keyword = True  # type: ignore[misc]


def test_intent_result_is_hashable():
    """Hashable so callers can memoize on it if they want to."""
    r1 = classify("build a tetris clone")
    r2 = classify("build a tetris clone")
    # Same input → same fields → equal + same hash.
    assert r1 == r2
    assert hash(r1) == hash(r2)


# ──────────────────────────────────────────────────────────────────────────
# Path A — _is_ambiguous + escalate_runtime_wants_build
# ──────────────────────────────────────────────────────────────────────────


class _StubResponse:
    def __init__(self, content: str):
        self.content = content


class _StubLLM:
    """Records each invoke + returns scripted responses."""

    def __init__(self, responses: list = None,
                 raise_on_call: Exception = None,
                 sleep_s: float = 0.0):
        self.responses = list(responses or [])
        self.raise_on_call = raise_on_call
        self.sleep_s = sleep_s
        self.calls: list = []

    def invoke(self, prompt: str):
        self.calls.append(prompt)
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.raise_on_call:
            raise self.raise_on_call
        if not self.responses:
            return _StubResponse(
                '{"force_dispatch": false, "confidence": 50, "reason": "x"}'
            )
        return _StubResponse(self.responses.pop(0))


class TestIsAmbiguous:
    """Each ambiguity pattern fires; unambiguous shapes don't."""

    def test_two_phrase_signals_fire(self):
        # Writer + build keyword (e.g. "write me a python script")
        intent = classify("write me a python script")
        assert intent.has_writer_verb and intent.has_build_keyword
        assert _is_ambiguous(intent)

    def test_audit_plus_build_keyword_fires(self):
        # "what did the researcher produce" — audit + build keyword
        intent = classify("what did the researcher produce last time")
        assert intent.has_audit_phrase and intent.has_build_keyword
        assert _is_ambiguous(intent)

    def test_schedule_plus_build_fires(self):
        # "every morning at 9 produce a digest" — sched + build keyword
        intent = classify("every morning at 9 produce a digest")
        assert intent.has_schedule_phrase and intent.has_build_keyword
        assert _is_ambiguous(intent)

    def test_build_keyword_with_suggestion_fires(self):
        intent = classify("got any ideas for an app to build")
        assert intent.has_build_keyword and intent.is_suggestion_seeking
        assert _is_ambiguous(intent)

    def test_polite_with_trailing_discussion_caught_by_regex(self):
        """The PR-#498 gap is now closed: polite imperative in the
        LEADING clause + trailing scope question correctly registers
        as discussion. ``runtime_wants_build`` returns False via the
        discussion veto — no LLM escalation needed.
        """
        intent = classify(
            "Could you build me a CRM, but first do you think we need user roles?"
        )
        assert intent.is_polite_imperative           # atomic flag still True
        assert intent.is_discussion_question         # last-clause check now fires
        assert intent.runtime_wants_build() is False  # discussion veto wins

    def test_clean_build_does_not_fire(self):
        intent = classify("build me a tetris clone")
        assert not _is_ambiguous(intent)

    def test_clean_chat_does_not_fire(self):
        intent = classify("hi loki, how are you today?")
        assert not _is_ambiguous(intent)

    def test_pure_audit_does_not_fire(self):
        # Audit phrase alone (no co-occurring build/notify) → unambiguous
        intent = classify("are these reports stale")
        assert intent.has_audit_phrase
        assert not intent.has_build_keyword
        assert not _is_ambiguous(intent)

    def test_pure_iterative_with_prior_does_not_fire(self):
        # Iterative-only on a prior-build session → regex's call is unambiguous
        intent = classify("fix the bug in the login form")
        assert intent.has_iterative_keyword
        assert not _is_ambiguous(intent)


class TestParseDispatchResponse:
    """Tolerant LLM JSON parsing for the dispatch verdict."""

    def test_strict_json(self):
        assert _parse_dispatch_response(
            '{"force_dispatch": true, "confidence": 90, "reason": "x"}'
        ) is True

    def test_code_fenced(self):
        assert _parse_dispatch_response(
            '```json\n{"force_dispatch": false}\n```'
        ) is False

    def test_with_trailing_prose(self):
        assert _parse_dispatch_response(
            '{"force_dispatch": true, "confidence": 80, "reason": "y"} done.'
        ) is True

    def test_unparseable_returns_none(self):
        assert _parse_dispatch_response("not json") is None
        assert _parse_dispatch_response("") is None
        assert _parse_dispatch_response(
            '{"force_dispatch": "maybe"}'
        ) is None


class TestEscalateRuntimeWantsBuild:
    """End-to-end: regex when confident, LLM on ambiguous, defensive on
    every LLM failure mode."""

    def test_unambiguous_skips_llm(self):
        """Regex confident → LLM not called at all."""
        stub = _StubLLM()
        intent = classify("build me a tetris clone")
        result = escalate_runtime_wants_build(
            intent, "build me a tetris clone", llm=stub)
        assert result is True   # regex says True
        assert len(stub.calls) == 0   # LLM not invoked

    def test_unambiguous_chat_skips_llm(self):
        stub = _StubLLM()
        intent = classify("hi loki, how are you today?")
        result = escalate_runtime_wants_build(
            intent, "hi loki, how are you today?", llm=stub)
        assert result is False
        assert len(stub.calls) == 0

    def test_ambiguous_llm_overrides_regex(self):
        """Ambiguous prompt + LLM returns the opposite verdict → LLM
        wins."""
        prompt = "every morning at 9 produce a digest"
        intent = classify(prompt)
        # Regex says True (build keyword "produce", no veto fires for
        # plain schedule_phrase + build). LLM says False — should win.
        assert intent.runtime_wants_build() is True
        stub = _StubLLM(responses=[
            '{"force_dispatch": false, "confidence": 90, "reason": "schedule"}'
        ])
        result = escalate_runtime_wants_build(intent, prompt, llm=stub)
        assert result is False
        assert len(stub.calls) == 1   # LLM WAS called (ambiguous)

    def test_ambiguous_llm_failure_falls_back_to_regex(self):
        """LLM raises → return regex result, no propagation."""
        prompt = "what did the researcher produce last time"  # ambiguous
        intent = classify(prompt)
        assert _is_ambiguous(intent)   # sanity
        regex_baseline = intent.runtime_wants_build()
        stub = _StubLLM(raise_on_call=RuntimeError("network down"))
        result = escalate_runtime_wants_build(intent, prompt, llm=stub)
        assert result == regex_baseline
        assert len(stub.calls) == 1   # we did try

    def test_ambiguous_llm_unparseable_falls_back_to_regex(self):
        """LLM returns garbage JSON → return regex result."""
        prompt = "what did the researcher produce last time"
        intent = classify(prompt)
        regex_baseline = intent.runtime_wants_build()
        stub = _StubLLM(responses=["this is not json"])
        result = escalate_runtime_wants_build(intent, prompt, llm=stub)
        assert result == regex_baseline

    def test_ambiguous_llm_timeout_falls_back_to_regex(self):
        """LLM hangs past timeout → return regex result, log a warning."""
        prompt = "what did the researcher produce last time"
        intent = classify(prompt)
        regex_baseline = intent.runtime_wants_build()
        # Stub sleeps for 2s; we set timeout to 0.2s so it definitely
        # exceeds.
        stub = _StubLLM(sleep_s=2.0)
        t0 = time.perf_counter()
        result = escalate_runtime_wants_build(
            intent, prompt, llm=stub, timeout_s=0.2)
        elapsed = time.perf_counter() - t0
        assert result == regex_baseline
        # Should have returned shortly after the timeout, not waited for
        # the full sleep.
        assert elapsed < 1.0, f"escalation didn't honor timeout (took {elapsed:.2f}s)"

    def test_llm_dispatch_prompt_renders_with_required_fields(self):
        """The dispatch prompt template must accept has_prior_build +
        prompt placeholders without KeyError."""
        rendered = LLM_DISPATCH_PROMPT.format(
            has_prior_build="false",
            prompt="build me a tetris clone",
        )
        assert "build me a tetris clone" in rendered
        assert "has_prior_build=false" in rendered

    def test_dispatch_prompt_is_canonical_source(self):
        """LLM_DISPATCH_PROMPT in intent.py is the source of truth — the
        benchmark module's BIASED variant must point at it."""
        from src.api.intent_benchmark import LLM_INTENT_PROMPT_BIASED
        assert LLM_INTENT_PROMPT_BIASED is LLM_DISPATCH_PROMPT
