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

from src.api.intent import (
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
    ])
    def test_positive(self, prompt):
        assert classify(prompt).is_discussion_question is True

    @pytest.mark.parametrize("prompt", [
        # Polite imperatives override the discussion gate.
        "can you build me a tetris clone?",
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
# Parity with the legacy detectors (deleted in commit 2)
# ──────────────────────────────────────────────────────────────────────────
#
# These tests prove `intent.classify()` is a behavior-equivalent
# superset of the legacy detectors before the migration commit removes
# them. The L1 intent corpus rows are the canonical inputs — for each
# row, the new predicates must match the legacy ones bit-for-bit.


def _legacy_outputs(prompt: str, has_prior_build: bool):
    """Run the legacy detectors. Imported lazily so the parity tests
    can be removed in the migration commit without import errors when
    the legacy entry points are gone."""
    from src.api import loki_planner as lp
    from src.api.runtime_wrapper import (
        _wants_build as rt_wants_build,
        _is_discussion_question,
    )
    return {
        "p_writer": lp._wants_writer(prompt),
        "p_build": lp._wants_build(prompt),
        "p_schedule": lp._wants_schedule(prompt),
        "p_audit": lp._wants_audit(prompt),
        "p_diagnostic": lp._wants_diagnostic(prompt),
        "r_build": rt_wants_build(prompt, has_prior_build=has_prior_build),
        "r_discussion": _is_discussion_question(prompt),
    }


def _new_outputs(prompt: str, has_prior_build: bool):
    r = classify(prompt)
    return {
        "p_writer": r.has_writer_verb,
        "p_build": r.planner_wants_build,
        "p_schedule": r.has_schedule_phrase,
        "p_audit": r.has_audit_phrase,
        "p_diagnostic": r.has_diagnostic_phrase,
        "r_build": r.runtime_wants_build(has_prior_build=has_prior_build),
        "r_discussion": r.is_discussion_question,
    }


def test_parity_with_legacy_for_corpus_rows():
    """Every L1 intent corpus row produces identical new vs legacy
    outputs. The corpus is the canonical input set; this test is the
    bridge that lets commit 2 delete the legacy entry points safely."""
    from tests.test_loki_l1_intent_corpus import CORPUS

    drift = []
    for case in CORPUS:
        legacy = _legacy_outputs(case.prompt, case.has_prior_build)
        new = _new_outputs(case.prompt, case.has_prior_build)
        if legacy != new:
            deltas = {k: (new[k], legacy[k])
                      for k in legacy if new[k] != legacy[k]}
            drift.append((case.id, case.prompt, deltas))

    if drift:
        pretty = "\n".join(
            f"  {cid}: {prompt!r}\n    delta (new, legacy): {d}"
            for cid, prompt, d in drift
        )
        pytest.fail(
            f"intent.classify() diverges from legacy on {len(drift)} "
            f"corpus rows:\n{pretty}"
        )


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
