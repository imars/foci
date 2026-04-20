"""Multi-page manifest detection (per_concept_sub_projects M1).

Covers the regex pass that turns a user prompt into a
``MultiPageManifest``. False positives are the main risk — the fan-out
orchestrator is cheap to run but noisier than a single-pipeline build,
so a wrongly-triggered multi-page dispatch on a plain "build a pomodoro
timer" prompt is a real regression. These tests pin the three guard
conditions (out-anchor, page-list, multi-page framing) so accidental
relaxation shows up in CI.
"""
from src.skills.multi_page import (
    MultiPageManifest,
    PageSpec,
    build_composition_query,
    build_page_query,
    detect_multi_page_intent,
)


# ── Positive matches ──────────────────────────────────────────────────────


def test_detect_with_explicit_numeric_count_at_end():
    m = detect_multi_page_intent(
        "build a 3-page portfolio site at out/portfolio/ with home, about, contact"
    )
    assert isinstance(m, MultiPageManifest)
    assert m.app_slug == "portfolio"
    assert [p.slug for p in m.pages] == ["home", "about", "contact"]
    assert m.composition_slug == "composition"


def test_detect_with_colon_page_list():
    m = detect_multi_page_intent(
        "build a 3-page site: home, about, contact at out/portfolio/"
    )
    assert m is not None
    assert m.app_slug == "portfolio"
    assert [p.slug for p in m.pages] == ["home", "about", "contact"]


def test_detect_with_multipage_keyword():
    m = detect_multi_page_intent(
        "build a multi-page site at out/foo/ with alpha, beta"
    )
    assert m is not None
    assert m.app_slug == "foo"
    assert [p.slug for p in m.pages] == ["alpha", "beta"]


def test_detect_handles_oxford_and():
    m = detect_multi_page_intent(
        "build a 3-page portfolio site at out/portfolio/ with home, about, and contact"
    )
    assert m is not None
    assert [p.slug for p in m.pages] == ["home", "about", "contact"]


def test_detect_filters_filler_tokens_from_page_list():
    # The 'site' token can bleed in on some phrasings — it must not
    # end up as a sub-project.
    m = detect_multi_page_intent(
        "build a 4-page site at out/place/ with home, about, contact, site"
    )
    assert m is not None
    assert "site" not in [p.slug for p in m.pages]


def test_detect_dedupes_repeated_pages():
    m = detect_multi_page_intent(
        "build a 3-page site at out/x/ with home, about, home, contact"
    )
    assert m is not None
    assert [p.slug for p in m.pages] == ["home", "about", "contact"]


# ── Negative matches — regressions the guards must reject ────────────────


def test_single_page_prompt_returns_none():
    assert detect_multi_page_intent("build a pomodoro timer") is None


def test_missing_out_anchor_returns_none():
    # Page list + multi-page keyword but no out/<slug>/ anchor → not
    # actionable; can't pin a task_slug.
    assert detect_multi_page_intent(
        "build a multi-page site with home, about, contact"
    ) is None


def test_missing_page_list_returns_none():
    # Has count + out anchor but no comma list.
    assert detect_multi_page_intent(
        "build a 3-page site at out/portfolio/"
    ) is None


def test_only_one_page_in_list_returns_none():
    # A single-item "list" isn't a list — leave to single-pipeline.
    assert detect_multi_page_intent(
        "build a 2-page site at out/x/ with home"
    ) is None


def test_empty_prompt_returns_none():
    assert detect_multi_page_intent("") is None
    assert detect_multi_page_intent(None) is None  # type: ignore[arg-type]


def test_page_count_mismatch_too_far_rejects():
    # "2-page" vs 4 slugs — regex probably picked up the wrong list;
    # safer to reject.
    assert detect_multi_page_intent(
        "build a 2-page site at out/x/ with home, about, contact, gallery"
    ) is None


# ── Derivations ──────────────────────────────────────────────────────────


def test_page_spec_defaults_filename_from_slug():
    p = PageSpec(slug="contact")
    assert p.filename == "contact.html"


def test_composition_spec_uses_index_html():
    m = detect_multi_page_intent(
        "build a 2-page site at out/site/ with alpha, beta"
    )
    assert m is not None
    comp = m.composition_spec
    assert comp.slug == "composition"
    assert comp.filename == "index.html"


def test_page_query_names_target_path_and_siblings():
    m = detect_multi_page_intent(
        "build a 3-page portfolio site at out/portfolio/ with home, about, contact"
    )
    q = build_page_query(m, m.pages[0])
    assert "out/portfolio/home/v1/home.html" in q
    assert "about/v1/about.html" in q
    assert "contact/v1/contact.html" in q
    # Must NOT tell the coder to link to itself — self-link in a nav
    # is fine but listing it as a sibling is a false positive.
    assert "home: out/portfolio/home" not in q


def test_composition_query_names_all_pages_and_landing_path():
    m = detect_multi_page_intent(
        "build a 3-page portfolio site at out/portfolio/ with home, about, contact"
    )
    q = build_composition_query(m)
    assert "out/portfolio/composition/v1/index.html" in q
    assert "home:" in q
    assert "about:" in q
    assert "contact:" in q
    # Contract: don't modify the page files.
    assert "do NOT modify" in q.lower() or "do not modify" in q.lower()


def test_all_sub_projects_includes_composition_last():
    m = detect_multi_page_intent(
        "build a 3-page portfolio site at out/portfolio/ with home, about, contact"
    )
    assert m.all_sub_projects() == ["home", "about", "contact", "composition"]
