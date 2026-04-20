"""Architect-proposed multi-page decomposition (M1 follow-up).

Covers the LLM-backed proposer path added after PR #370's explicit
trigger landed:
    - ``has_multi_page_intent`` keyword gate (positive + negative).
    - ``propose_multi_page_manifest`` parsing + validation with a
      stubbed LLM (no network, <1s).
"""
from __future__ import annotations

import pytest

from src.runtime.multipage import (
    MultiPageManifest,
    PageSpec,
    has_multi_page_intent,
    propose_multi_page_manifest,
)


class _FakeLLM:
    """Minimal LLM stub returning a pre-baked content string."""

    def __init__(self, content: str):
        self._content = content

    def invoke(self, prompt: str):
        class _Resp:
            pass
        r = _Resp()
        r.content = self._content
        return r


class _FailingLLM:
    def invoke(self, prompt: str):
        raise RuntimeError("provider is down")


class TestHasMultiPageIntent:
    @pytest.mark.parametrize("prompt", [
        "build a multi-page site about bakeries",
        "make a 3-page blog",
        "i want several pages covering our mission and products",
        "build a website with pages for our team and contact",
        "a site containing pages about the menu and hours",
        "multiple pages: one for staff, one for bookings",
    ])
    def test_positive(self, prompt):
        assert has_multi_page_intent(prompt), prompt

    @pytest.mark.parametrize("prompt", [
        "build a pomodoro timer",
        "write a page about Ragnarok",
        "one-page app with a solver",
        "a page listing is a data structure — write one",
        "",
        None,
    ])
    def test_negative(self, prompt):
        assert not has_multi_page_intent(prompt), prompt


class TestProposeMultiPageManifest:
    def test_parses_valid_manifest(self):
        llm = _FakeLLM(
            '{"app_slug": "bakery", "pages": ['
            '{"slug": "home", "scope": "intro + hero"},'
            '{"slug": "menu", "scope": "items + prices"},'
            '{"slug": "contact", "scope": "hours + address"}]}'
        )
        m = propose_multi_page_manifest(
            "build a bakery website with pages for menu and contact", llm)
        assert isinstance(m, MultiPageManifest)
        assert m.app_slug == "bakery"
        assert m.page_slugs() == ["home", "menu", "contact"]
        assert m.pages[0].scope == "intro + hero"

    def test_strips_markdown_fences(self):
        llm = _FakeLLM(
            '```json\n'
            '{"app_slug": "docs", "pages": ['
            '{"slug": "intro", "scope": "start here"},'
            '{"slug": "api", "scope": "reference"}]}\n'
            '```'
        )
        m = propose_multi_page_manifest("docs site with pages", llm)
        assert m is not None
        assert m.app_slug == "docs"
        assert m.page_slugs() == ["intro", "api"]

    def test_extracts_json_from_mixed_text(self):
        # Some LLMs emit "Here's the manifest: {...} Hope this helps!"
        llm = _FakeLLM(
            'Sure, here is the manifest: '
            '{"app_slug": "shop", "pages": ['
            '{"slug": "products"},{"slug": "checkout"}]} '
            'Let me know if you need changes.'
        )
        m = propose_multi_page_manifest("shop with pages", llm)
        assert m is not None
        assert m.page_slugs() == ["products", "checkout"]

    def test_null_app_slug_declines(self):
        llm = _FakeLLM('{"app_slug": null, "pages": []}')
        m = propose_multi_page_manifest("hello", llm)
        assert m is None

    def test_fewer_than_two_pages_rejected(self):
        llm = _FakeLLM(
            '{"app_slug": "solo", "pages": [{"slug": "home"}]}')
        assert propose_multi_page_manifest(
            "multi-page site with one page", llm) is None

    def test_composition_slug_filtered_out(self):
        # Even if the LLM proposes "composition" as a page, we filter
        # it — that slug is reserved for the shared-shell sub-project.
        llm = _FakeLLM(
            '{"app_slug": "site", "pages": ['
            '{"slug": "home"},{"slug": "composition"},{"slug": "about"}]}'
        )
        m = propose_multi_page_manifest("multi-page site", llm)
        assert m is not None
        assert "composition" not in m.page_slugs()
        assert m.page_slugs() == ["home", "about"]

    def test_dedupes_proposed_slugs(self):
        llm = _FakeLLM(
            '{"app_slug": "dupes", "pages": ['
            '{"slug": "home"},{"slug": "about"},{"slug": "home"}]}'
        )
        m = propose_multi_page_manifest("multi-page site", llm)
        assert m is not None
        assert m.page_slugs() == ["home", "about"]

    def test_invalid_slug_shape_rejected(self):
        # Slugs must be kebab-case; "Home Page" (space + caps) is not.
        llm = _FakeLLM(
            '{"app_slug": "site", "pages": ['
            '{"slug": "Home Page"},{"slug": "about"},{"slug": "contact"}]}'
        )
        m = propose_multi_page_manifest("multi-page site", llm)
        # Two valid slugs survive filtering — manifest still viable.
        assert m is not None
        assert "Home Page" not in m.page_slugs()
        assert m.page_slugs() == ["about", "contact"]

    def test_invalid_app_slug_rejected(self):
        llm = _FakeLLM(
            '{"app_slug": "My Site", "pages": ['
            '{"slug": "home"},{"slug": "about"}]}')
        assert propose_multi_page_manifest(
            "multi-page site", llm) is None

    def test_llm_failure_returns_none(self):
        assert propose_multi_page_manifest(
            "multi-page site", _FailingLLM()) is None

    def test_missing_llm_returns_none(self):
        assert propose_multi_page_manifest("anything", None) is None

    def test_empty_prompt_returns_none(self):
        assert propose_multi_page_manifest(
            "", _FakeLLM("{}")) is None

    def test_garbage_response_returns_none(self):
        assert propose_multi_page_manifest(
            "multi-page site",
            _FakeLLM("I'm not sure what you mean.")) is None

    def test_scope_is_truncated(self):
        # The proposer truncates scope strings so a runaway LLM can't
        # inflate the per-page prompt beyond a sensible budget.
        llm = _FakeLLM(
            '{"app_slug": "big", "pages": ['
            '{"slug": "home", "scope": "' + ("x" * 500) + '"},'
            '{"slug": "about", "scope": "tiny"}]}'
        )
        m = propose_multi_page_manifest("multi-page big site", llm)
        assert m is not None
        assert len(m.pages[0].scope) <= 200
