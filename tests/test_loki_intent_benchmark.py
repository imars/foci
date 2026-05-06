"""Tests for the Path A vs Path B intent benchmark harness.

The benchmark itself runs against a real LLM and is too slow + costed
for default CI — those runs happen via ``tools/intent_benchmark.py``.
This file covers:

  * Corpus invariants — every required ambiguity class is represented,
    every row has a non-empty rationale, ids are unique, etc.
  * Harness shape — running the corpus through a deterministic stub
    LLM produces a well-formed ``BenchmarkReport`` whose aggregate
    counters add up correctly.
  * LLM-response parser — tolerant to code fences and trailing prose.

Adding new ambiguity classes or rows: update the corpus first, then
add a row to the relevant ``test_*`` if the contract widens.
"""
from __future__ import annotations

from typing import Any, List, Optional

import pytest

from src.api.intent_benchmark import (
    AMBIGUITY_CLASSES,
    BENCHMARK_CORPUS,
    LLM_INTENT_PROMPT,
    LLM_INTENT_PROMPT_BIASED,
    LLM_INTENT_PROMPT_NEUTRAL,
    PROMPT_VARIANTS,
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRow,
    _parse_llm_response,
    run_benchmark,
)


# ──────────────────────────────────────────────────────────────────────────
# Corpus invariants
# ──────────────────────────────────────────────────────────────────────────


def test_corpus_non_empty():
    assert len(BENCHMARK_CORPUS) >= 30, (
        "corpus should have ≥30 rows to drive a Path A vs B decision"
    )


def test_corpus_ids_unique():
    ids = [c.id for c in BENCHMARK_CORPUS]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, f"duplicate corpus ids: {dupes}"


def test_every_ambiguity_class_has_at_least_three_rows():
    """A class that drops below 3 rows isn't statistically useful for
    this benchmark. The sanity-anchor class is exempt — it's two
    rows by design (one positive, one negative)."""
    counts: dict[str, int] = {}
    for c in BENCHMARK_CORPUS:
        counts[c.category] = counts.get(c.category, 0) + 1
    short = {k: v for k, v in counts.items()
             if k in AMBIGUITY_CLASSES and v < 3}
    assert not short, f"ambiguity classes with <3 rows: {short}"


def test_every_row_has_rationale():
    """Every truth label needs a one-line justification — without it,
    the user can't sign off in the PR."""
    blank = [c.id for c in BENCHMARK_CORPUS
             if not (c.rationale or "").strip()]
    assert not blank, f"rows missing rationale: {blank}"


def test_corpus_covers_both_truth_values():
    """Need both True (force-dispatch) and False (don't) labels in the
    corpus, otherwise the regex_right rate is meaningless."""
    truths = {c.truth for c in BENCHMARK_CORPUS}
    assert truths == {True, False}, (
        f"corpus must cover both truth values; got {truths}"
    )


def test_iterative_class_has_both_prior_build_states():
    """The iterative class is the one place where ``has_prior_build``
    flips the truth value. Need at least one row each side."""
    rows = [c for c in BENCHMARK_CORPUS
            if c.category == "iterative-ambiguous-session"]
    fresh = any(not c.has_prior_build for c in rows)
    prior = any(c.has_prior_build for c in rows)
    assert fresh and prior, (
        "iterative class must have at least one fresh and one "
        "has_prior_build=True row"
    )


# ──────────────────────────────────────────────────────────────────────────
# Parser tolerance
# ──────────────────────────────────────────────────────────────────────────


class TestParseLLMResponse:
    def test_strict_json(self):
        v, c, r = _parse_llm_response(
            '{"force_dispatch": true, "confidence": 90, "reason": "build verb"}')
        assert v is True and c == 90 and r == "build verb"

    def test_code_fenced(self):
        v, c, r = _parse_llm_response(
            '```json\n{"force_dispatch": false, "confidence": 70, '
            '"reason": "scope question"}\n```')
        assert v is False and c == 70

    def test_with_trailing_prose(self):
        v, c, r = _parse_llm_response(
            '{"force_dispatch": true, "confidence": 80, "reason": "tetris"} '
            'I am confident in this answer.')
        # The strict parse fails, but the regex extractor finds the object.
        assert v is True

    def test_confidence_clamped(self):
        v, c, _ = _parse_llm_response(
            '{"force_dispatch": false, "confidence": 200, "reason": "x"}')
        assert v is False and c == 100

    def test_invalid_returns_none(self):
        assert _parse_llm_response("not json at all") == (None, None, None)
        assert _parse_llm_response("") == (None, None, None)
        assert _parse_llm_response('{"force_dispatch": "maybe"}') == (
            None, None, None)


# ──────────────────────────────────────────────────────────────────────────
# Harness smoke (stub LLM — deterministic, no network)
# ──────────────────────────────────────────────────────────────────────────


class _StubLLM:
    """Deterministic stub that returns the truth verdict for every prompt.

    Lets us run the harness shape end-to-end without a real LLM call.
    The marker is the corpus row's ``case.truth`` — the stub looks the
    answer up by prompt to mimic a perfect classifier.
    """

    def __init__(self, *, perfect: bool = True,
                 always: Optional[bool] = None,
                 broken_response: Optional[str] = None):
        self.perfect = perfect
        self.always = always
        self.broken_response = broken_response
        self._truth_by_prompt: dict[tuple[str, bool], bool] = {
            (c.prompt, c.has_prior_build): c.truth
            for c in BENCHMARK_CORPUS
        }
        self.calls: List[str] = []

    def invoke(self, prompt: str) -> Any:
        self.calls.append(prompt)
        if self.broken_response is not None:
            return _StubResponse(self.broken_response)
        if self.always is not None:
            verdict = self.always
        else:
            # Match by scanning the rendered prompt for any corpus
            # row's literal text. Robust to trailing instructions in
            # the LLM_INTENT_PROMPT template that follow `message:`.
            # The has_prior_build extraction is line-anchored — the
            # template body explains the rule using literal
            # `has_prior_build=true` and `=false` strings, so an
            # unanchored substring check would always be True.
            import re as _re_local
            m = _re_local.search(
                r"(?m)^has_prior_build=(true|false)$", prompt)
            has_prior = (m.group(1) == "true") if m else False
            verdict = False
            for (corpus_prompt, corpus_prior), truth in \
                    self._truth_by_prompt.items():
                if corpus_prior == has_prior and corpus_prompt in prompt:
                    verdict = truth
                    break
            if not self.perfect:
                verdict = not verdict
        return _StubResponse(
            f'{{"force_dispatch": {str(verdict).lower()}, '
            f'"confidence": 95, "reason": "stub"}}'
        )


class _StubResponse:
    def __init__(self, content: str):
        self.content = content


def test_run_benchmark_with_perfect_stub():
    """A stub that returns truth for every row → llm_right == total."""
    stub = _StubLLM(perfect=True)
    report = run_benchmark(stub, model_label="stub-perfect")
    assert report.total == len(BENCHMARK_CORPUS)
    assert report.llm_right == report.total
    assert report.llm_parse_failures == 0
    # Aggregate counters add up coherently.
    assert (report.disagree_regex_right + report.disagree_llm_right
            + report.disagree_both_wrong + report.agree) == report.total


def test_run_benchmark_with_inverted_stub():
    """A stub that returns the WRONG verdict for every row → llm_right == 0."""
    stub = _StubLLM(perfect=False)
    report = run_benchmark(stub, model_label="stub-inverted")
    assert report.llm_right == 0
    assert report.llm_parse_failures == 0


def test_run_benchmark_with_always_true_stub():
    """A stub that always says force_dispatch=True. LLM right rate
    equals the share of corpus rows whose truth is True."""
    stub = _StubLLM(always=True)
    report = run_benchmark(stub, model_label="stub-always-true")
    expected = sum(1 for c in BENCHMARK_CORPUS if c.truth is True)
    assert report.llm_right == expected


def test_run_benchmark_handles_parse_failures():
    """Broken LLM output → llm_parse_failures counts those rows; the
    aggregates still add up."""
    stub = _StubLLM(broken_response="this is not json")
    report = run_benchmark(stub, model_label="stub-broken")
    assert report.llm_parse_failures == report.total
    # Disagreement counters only count rows where llm_verdict is not None.
    assert report.disagree_regex_right == 0
    assert report.disagree_llm_right == 0
    assert report.disagree_both_wrong == 0


def test_report_summary_md_renders_without_crash():
    stub = _StubLLM(perfect=True)
    report = run_benchmark(stub, model_label="stub-render-check")
    md = report.summary_md()
    assert "Intent benchmark" in md
    assert "Regex right" in md
    assert "LLM right" in md
    assert "Agreement" in md


def test_report_as_json_roundtrips_to_dict():
    import json
    stub = _StubLLM(perfect=True)
    report = run_benchmark(stub, model_label="stub-json-check")
    data = json.loads(report.as_json())
    assert data["model"] == "stub-render-check" or \
        data["model"] == "stub-json-check"
    assert "rows" in data and len(data["rows"]) == report.total


def test_on_row_callback_invoked_per_row():
    seen: List[BenchmarkRow] = []
    stub = _StubLLM(perfect=True)
    run_benchmark(stub, model_label="stub-cb",
                  on_row=lambda r: seen.append(r))
    assert len(seen) == len(BENCHMARK_CORPUS)
    assert all(isinstance(r, BenchmarkRow) for r in seen)


def test_on_row_callback_failure_is_non_fatal():
    """A throwing callback must not crash the run."""
    def bad_cb(r):
        raise RuntimeError("intentional")

    stub = _StubLLM(perfect=True)
    report = run_benchmark(stub, model_label="stub-bad-cb",
                           on_row=bad_cb)
    assert report.total == len(BENCHMARK_CORPUS)


# ──────────────────────────────────────────────────────────────────────────
# LLM prompt sanity
# ──────────────────────────────────────────────────────────────────────────


def test_llm_prompt_includes_required_placeholders():
    """The prompt template must take both ``has_prior_build`` and
    ``prompt`` — without either, the LLM lacks the context to answer."""
    for variant_name, template in PROMPT_VARIANTS.items():
        assert "{has_prior_build}" in template, \
            f"variant {variant_name!r} missing has_prior_build placeholder"
        assert "{prompt}" in template, \
            f"variant {variant_name!r} missing prompt placeholder"


def test_llm_prompt_renders_for_a_row():
    """No KeyError / IndexError when formatted against a real corpus row."""
    case = BENCHMARK_CORPUS[0]
    for template in PROMPT_VARIANTS.values():
        rendered = template.format(
            has_prior_build=str(case.has_prior_build).lower(),
            prompt=case.prompt,
        )
        assert case.prompt in rendered


# ──────────────────────────────────────────────────────────────────────────
# Prompt-variant selection
# ──────────────────────────────────────────────────────────────────────────


def test_prompt_variants_registry_has_biased_and_neutral():
    assert set(PROMPT_VARIANTS) == {"biased", "neutral"}


def test_legacy_alias_points_at_biased():
    """LLM_INTENT_PROMPT (legacy name) is the biased template — keeps
    pre-variant callers / archived JSON results meaningful."""
    assert LLM_INTENT_PROMPT is LLM_INTENT_PROMPT_BIASED


def test_neutral_prompt_omits_category_hints():
    """The whole point of the neutral variant is to NOT name the
    categories that map to False. If a future edit accidentally
    re-introduces the policy list, this test catches it."""
    blocklist = [
        "prose, audit",          # the explicit category enumeration
        "suggestion-seeking",
        "scope/discussion",
        "Be conservative",
    ]
    for phrase in blocklist:
        assert phrase not in LLM_INTENT_PROMPT_NEUTRAL, (
            f"neutral prompt contains policy-leading phrase {phrase!r} — "
            f"that defeats the purpose of the neutral variant"
        )


def test_biased_prompt_keeps_category_hints():
    """Sanity check for the comparison — the biased prompt MUST still
    name the categories. If both prompts become neutral, the
    biased-vs-neutral A/B loses its meaning."""
    assert "prose, audit, discussion" in LLM_INTENT_PROMPT_BIASED


def test_run_benchmark_accepts_neutral_variant():
    """Wire-through check — the variant flag actually changes which
    template the LLM sees."""
    captured: List[str] = []

    class _CapturingStub:
        def invoke(self, prompt: str):
            captured.append(prompt)
            return _StubResponse(
                '{"force_dispatch": false, "confidence": 50, "reason": "x"}'
            )

    run_benchmark(
        _CapturingStub(),
        model_label="capture",
        prompt_variant="neutral",
        # Single-case corpus to keep the assertion simple.
        corpus=[BENCHMARK_CORPUS[0]],
    )
    assert len(captured) == 1
    assert "Be conservative" not in captured[0], (
        "biased phrasing leaked into a 'neutral' run"
    )


def test_run_benchmark_rejects_unknown_variant():
    with pytest.raises(ValueError, match="unknown prompt_variant"):
        run_benchmark(
            _StubLLM(perfect=True),
            model_label="bad-variant",
            prompt_variant="biased-extra-policy",
            corpus=[BENCHMARK_CORPUS[0]],
        )


def test_report_records_variant_for_traceability():
    """Saved JSON / markdown need to know which prompt produced the
    numbers — otherwise a future reader can't tell biased vs neutral
    runs apart."""
    report = run_benchmark(
        _StubLLM(perfect=True),
        model_label="variant-trace",
        prompt_variant="neutral",
        corpus=[BENCHMARK_CORPUS[0]],
    )
    assert report.prompt_variant == "neutral"
    assert "neutral prompt" in report.summary_md()


# ──────────────────────────────────────────────────────────────────────────
# Hybrid (Path A) classifier — third column in the report
# ──────────────────────────────────────────────────────────────────────────


def test_report_includes_hybrid_metrics():
    """Every report carries hybrid_right + hybrid_escalations +
    hybrid_llm_skipped, derived from the same LLM responses without a
    second round of calls."""
    report = run_benchmark(
        _StubLLM(perfect=True),
        model_label="hybrid-shape",
        corpus=BENCHMARK_CORPUS,
    )
    # Hybrid escalations + skipped account for every row.
    assert (report.hybrid_escalations + report.hybrid_llm_skipped
            == report.total)
    # Perfect-stub LLM → hybrid is at least as accurate as regex.
    assert report.hybrid_right >= report.regex_right


def test_hybrid_skips_unambiguous_rows():
    """On unambiguous rows, hybrid uses regex output verbatim (no LLM
    influence). Confirm via a stub that ALWAYS says True: hybrid still
    matches regex for unambiguous rows."""
    stub = _StubLLM(always=True)
    report = run_benchmark(
        stub,
        model_label="hybrid-skip-check",
        corpus=BENCHMARK_CORPUS,
    )
    # For each row, if not ambiguous, hybrid_verdict must == regex_verdict
    # regardless of what the always-true stub said.
    for row in report.rows:
        if not row.is_ambiguous:
            assert row.hybrid_verdict == row.regex_verdict, (
                f"unambiguous row {row.case_id} let LLM override regex"
            )


def test_hybrid_uses_llm_on_ambiguous_rows():
    """On ambiguous rows where the LLM produces a parseable answer,
    hybrid takes the LLM verdict."""
    # Always-true stub: any ambiguous row's hybrid should be True.
    stub = _StubLLM(always=True)
    report = run_benchmark(
        stub,
        model_label="hybrid-llm-on-ambig",
        corpus=BENCHMARK_CORPUS,
    )
    ambiguous_rows = [r for r in report.rows if r.is_ambiguous]
    assert len(ambiguous_rows) > 0, (
        "test corpus expected to have at least one ambiguous row "
        "by _is_ambiguous's heuristic — none found"
    )
    for row in ambiguous_rows:
        # Stub returned True for everything; LLM verdict should be True;
        # hybrid should follow.
        assert row.llm_verdict is True
        assert row.hybrid_verdict is True


def test_hybrid_falls_back_when_llm_parse_fails_on_ambiguous():
    """Ambiguous row + LLM parse failure → hybrid must fall back to
    regex, NOT carry None."""
    stub = _StubLLM(broken_response="not json")
    report = run_benchmark(
        stub,
        model_label="hybrid-parse-fallback",
        corpus=BENCHMARK_CORPUS,
    )
    # Every row's hybrid should be a bool (never None).
    for row in report.rows:
        assert isinstance(row.hybrid_verdict, bool), (
            f"row {row.case_id} hybrid_verdict was {row.hybrid_verdict!r}"
        )
        # On ambiguous + parse-fail, hybrid == regex (the fallback).
        if row.is_ambiguous:
            assert row.hybrid_verdict == row.regex_verdict


def test_summary_md_renders_hybrid_metrics():
    report = run_benchmark(
        _StubLLM(perfect=True),
        model_label="hybrid-render",
        corpus=BENCHMARK_CORPUS,
    )
    md = report.summary_md()
    assert "Hybrid right (Path A)" in md
    assert "escalations" in md
    assert "regex-only" in md
