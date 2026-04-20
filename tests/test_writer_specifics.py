"""Unit tests for writer_pipeline's extractor + source-block renderer.

These lock in the regressions from today's hallucinated-dispatch
incident: invented precision like "four M0-class leaks", "Six of
eleven calls", "03:17 UTC" used to slide past the specifics
extractor and escape the fact-check.
"""
from __future__ import annotations

from src.agents.writer_pipeline import (
    _extract_specifics,
    _render_sources_block,
)


# ── _extract_specifics ─────────────────────────────────────────────────


def test_word_number_with_noun_is_caught():
    out = " ".join(_extract_specifics(
        "Commit 898cb98 merged four M0-class pinned-state leaks."
    )).lower()
    assert "four" in out
    assert "m0" in out or "m0-class" in out


def test_n_of_m_phrase_is_caught():
    """The specific failure from 2026-04-20 08:00 publisher run."""
    out = _extract_specifics(
        "Six of eleven calls that were leaking caller=null are now tagged."
    )
    joined = " ".join(out).lower()
    assert "six of eleven" in joined


def test_three_days_of_x_is_caught():
    """Hallucinated duration from the Heimdall article."""
    out = " ".join(_extract_specifics(
        "Three days of integration chaos, one release, a unified surface."
    )).lower()
    assert "three" in out


def test_eight_servers_in_cities_is_caught():
    """The fabricated 'eight servers in Reykjavik, Singapore, and
    Buenos Aires' pattern from the infrastructure-update article."""
    text = ("At 03:17 UTC, eight servers in Reykjavik, Singapore, "
            "and Buenos Aires booted in unison.")
    out = _extract_specifics(text)
    joined = " ".join(out).lower()
    assert "eight servers" in joined
    # And the named cities still caught by the proper-noun pass.
    assert "reykjavik" in joined
    assert "buenos aires" in joined


def test_ordinary_prose_does_not_explode():
    """The extractor should tolerate mundane text without crashing
    or flagging every common word."""
    out = _extract_specifics(
        "The writer drafted the piece; the reader will decide."
    )
    # At most a few false positives — not dozens.
    assert len(out) < 5


def test_real_citations_still_extracted():
    """Digit-number + context word still caught (regression guard on
    the original extractor — we added to it, didn't replace it)."""
    out = " ".join(_extract_specifics(
        "A survey of 2,300 executives and 40 million users."
    ))
    assert "2,300" in out
    assert "40" in out  # matches "40 million"


# ── _render_sources_block ──────────────────────────────────────────────


def _sample_sources():
    return [
        {"title": "PR #350 routing forward-pin",
         "url": "commit:cf9e426",
         "snippet": "Audit + forward pinned state through non-fix-turn paths.",
         "date": "2026-04-19"},
        {"title": "docs/design/valhalla.md",
         "url": "file:docs/design/valhalla.md",
         "snippet": "Valhalla is the upgrade that lets Loki run a business in parallel.",
         "date": ""},
    ]


def test_render_sources_block_lists_all_sources_with_numbers():
    block = _render_sources_block(
        _sample_sources(),
        subject="Valhalla", angle="federation design",
        provenance="inward",
    )
    assert "[1]" in block
    assert "[2]" in block
    assert "PR #350" in block
    assert "valhalla.md" in block
    assert "Chosen subject:** Valhalla" in block
    assert "Intended angle:** federation" in block


def test_render_sources_block_web_vs_inward_preamble_differs():
    """LLM must see different framing — web sources are external
    findings; inward sources are 'if not here, it did not happen'."""
    srcs = _sample_sources()
    web = _render_sources_block(srcs, provenance="web")
    inward = _render_sources_block(srcs, provenance="inward")
    assert "web search" in web.lower()
    assert "codebase" in inward.lower() or "git history" in inward.lower()
    # Inward preamble carries the stronger hallucination warning.
    assert "did not happen" in inward or "if it" in inward


def test_render_sources_block_citation_rules_present():
    """The rules must appear in every block regardless of provenance —
    that's what the LLM actually reads."""
    for prov in ("web", "inward"):
        block = _render_sources_block(_sample_sources(), provenance=prov)
        assert "Citation rules" in block
        assert "[n]" in block  # the inline-citation marker rule
