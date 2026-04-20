"""Multi-page manifest + query-builder tests (M1).

Design: docs/design/per_concept_sub_projects.md §7 Milestone 1.

Covers the pure helpers in ``src/runtime/multipage.py``:
    - prompt detection (positive and negative)
    - page-list parsing
    - per-page and composition query construction
    - the composition read-only contract (prompt must say so)
"""
from __future__ import annotations

import pytest

from src.runtime.multipage import (
    COMPOSITION_SLUG,
    MultiPageManifest,
    PageSpec,
    _split_page_list,
    build_index_query,
    build_page_query,
    build_style_query,
    detect_multi_page,
)


class TestDetectMultiPage:
    def test_three_page_portfolio(self):
        prompt = (
            "build a 3-page portfolio site at out/portfolio/ "
            "with home, about, contact"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert m.app_slug == "portfolio"
        assert m.page_slugs() == ["home", "about", "contact"]

    def test_explicit_multipage_keyword(self):
        prompt = (
            "create a multi-page site at out/docs/ with pages intro, "
            "guide, api, faq"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert m.app_slug == "docs"
        assert m.page_slugs() == ["intro", "guide", "api", "faq"]

    def test_several_pages(self):
        prompt = (
            "Please build several pages at out/shop/: products and "
            "checkout"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert m.app_slug == "shop"
        assert m.page_slugs() == ["products", "checkout"]

    def test_and_joined_list(self):
        prompt = (
            "4-page site at out/blog/ with home, posts, tags and about"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert m.page_slugs() == ["home", "posts", "tags", "about"]

    def test_single_page_prompt_returns_none(self):
        # No multi-page cue — shouldn't trip.
        prompt = "build a pomodoro timer at out/pomodoro/"
        assert detect_multi_page(prompt) is None

    def test_missing_app_path_returns_none(self):
        prompt = "build a 3-page site with home, about, contact"
        assert detect_multi_page(prompt) is None

    def test_only_one_page_returns_none(self):
        # Multi-page cue present but the list parses to a single slug.
        prompt = "build a multi-page site at out/solo/ with home"
        assert detect_multi_page(prompt) is None

    def test_empty_prompt(self):
        assert detect_multi_page("") is None
        assert detect_multi_page(None) is None  # type: ignore[arg-type]

    def test_composition_in_user_list_is_filtered(self):
        # Users cannot reserve the composition sub-project slug as a
        # page — it collides with the shared-shell sub-project dir.
        prompt = (
            "multi-page site at out/portfolio/ with home, composition, "
            "about"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert "composition" not in m.page_slugs()
        # Remaining list still parses correctly.
        assert m.page_slugs() == ["home", "about"]

    def test_dedupe_preserves_first_seen(self):
        prompt = (
            "build a 3-page site at out/dupes/ with home, about, home"
        )
        m = detect_multi_page(prompt)
        assert m is not None
        assert m.page_slugs() == ["home", "about"]


class TestSplitPageList:
    def test_simple_csv(self):
        assert _split_page_list("home, about, contact") == [
            "home", "about", "contact"]

    def test_and_separator(self):
        assert _split_page_list("home, about and contact") == [
            "home", "about", "contact"]

    def test_first_kebab_token(self):
        # "home page" → "home"; scope descriptors after the slug are
        # dropped at this stage.
        assert _split_page_list("home page, about page, contact") == [
            "home", "about", "contact"]

    def test_slash_separator(self):
        assert _split_page_list("home/about/contact") == [
            "home", "about", "contact"]

    def test_trailing_period(self):
        assert _split_page_list("home, about, contact.") == [
            "home", "about", "contact"]


class TestAllSubProjects:
    def test_composition_always_last(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        assert m.all_sub_projects() == ["home", "about", COMPOSITION_SLUG]


class TestPageQuery:
    def test_page_query_names_nested_path(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about"), PageSpec("contact")],
        )
        q = build_page_query(m, m.pages[0])
        assert "out/portfolio/home/v1/home.html" in q
        # Siblings are named in the nav requirement.
        assert "about/v1/about.html" in q
        assert "contact/v1/contact.html" in q
        # Shared stylesheet reference uses the unversioned symlink,
        # not a hard-coded v1 — tester retries can bump the stylesheet
        # to v2/v3 and the symlink always tracks the latest good one.
        assert 'href="../../composition/style.css"' in q
        assert 'href="../../composition/v1/style.css"' not in q

    def test_page_query_scope_is_injected(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home", scope="intro + hero"),
                   PageSpec("about")],
        )
        q = build_page_query(m, m.pages[0])
        assert "intro + hero" in q

    def test_page_query_tells_coder_not_to_build_siblings(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_page_query(m, m.pages[1])
        # Explicit guard so the coder doesn't rebuild the whole app.
        assert "other pages" in q.lower()
        assert "separate sub-project" in q.lower()


class TestIndexQuery:
    def test_index_query_names_every_page(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about"), PageSpec("contact")],
        )
        q = build_index_query(m)
        for p in ("home", "about", "contact"):
            assert f"{p}/v1/{p}.html" in q

    def test_index_query_names_index_html_path_only(self):
        """Index run must NOT ask for style.css.

        The split exists because asking for both in one run silently
        dropped style.css. If this test breaks, the single-file
        contract has regressed.
        """
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_index_query(m)
        assert "out/portfolio/composition/v1/index.html" in q
        # Prompt may mention style.css via the <link> directive, but
        # must not instruct the coder to WRITE it.
        assert "Write ONE file" in q
        assert "do NOT write style.css" in q

    def test_index_query_says_pages_are_read_only(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_index_query(m)
        assert "READ-ONLY" in q
        assert "do NOT edit" in q
        assert "contract violation" in q.lower()


class TestStyleQuery:
    def test_style_query_names_style_css_path_only(self):
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_style_query(m)
        assert "out/portfolio/composition/v1/style.css" in q
        assert "Write ONE file" in q

    def test_style_query_lists_index_and_pages_as_read_only(self):
        """Style run must flag index.html + page files as read-only.

        The stylesheet run fires after index.html is written. Both
        index.html and the pages are inputs the coder reads for class
        names; writing to any of them is a contract violation.
        """
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_style_query(m)
        assert "out/portfolio/composition/v1/index.html" in q
        assert "out/portfolio/home/v1/home.html" in q
        assert "out/portfolio/about/v1/about.html" in q
        assert "READ-ONLY" in q
        assert "do NOT edit" in q
        assert "contract violation" in q.lower()

    def test_style_query_references_unversioned_symlink_paths(self):
        """Prompt must spell out the unversioned <link> paths.

        Pages reference ``../../composition/style.css``; the landing
        page references ``../style.css``. Both resolve through the
        unversioned symlink at out/<app>/composition/style.css so
        tester retries that bump the stylesheet to v2/v3 don't leave
        the pages linking into a stale prose-filled v1.
        """
        m = MultiPageManifest(
            app_slug="portfolio",
            pages=[PageSpec("home"), PageSpec("about")],
        )
        q = build_style_query(m)
        assert "../../composition/style.css" in q
        assert 'href="../style.css"' in q
        # The write target names the versioned path (composition/v1/
        # style.css), but no <link href> directive should point at it —
        # hard-coded v1 hrefs were the bug this split guards against.
        assert 'href="../../composition/v1/style.css"' not in q
        assert 'href="style.css"' not in q  # too-short (no ../) is also wrong
