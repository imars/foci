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
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRow,
    LLM_INTENT_PROMPT,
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
    assert "{has_prior_build}" in LLM_INTENT_PROMPT
    assert "{prompt}" in LLM_INTENT_PROMPT


def test_llm_prompt_renders_for_a_row():
    """No KeyError / IndexError when formatted against a real corpus row."""
    case = BENCHMARK_CORPUS[0]
    rendered = LLM_INTENT_PROMPT.format(
        has_prior_build=str(case.has_prior_build).lower(),
        prompt=case.prompt,
    )
    assert case.prompt in rendered
