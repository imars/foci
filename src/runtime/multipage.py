"""Multi-page sub-project manifest + orchestration helpers (M1).

Design: docs/design/per_concept_sub_projects.md §7 Milestone 1.

A multi-page app is a collection of per-page sub-projects plus one
``composition`` sub-project owning the shared shell (landing page,
shared CSS, nav fragment). Each entry lives at a predictable path:

    out/<app>/<page>/v{N}/<page>.html        # page sub-projects
    out/<app>/composition/v{N}/index.html    # composition

The orchestrator (``EventEmittingRuntime._run_multipage_pipeline``)
dispatches the existing PARuntime pipeline once per page with a pinned
``sub_project`` + ``target_filename``, then once more for composition.
Per-run observations tag ``sub_project`` so miner/metrics can group by
page. No conceptual diffing, no feature-level decomposition — just a
file-level fan-out.

This module is pure: manifest shape, user-explicit prompt detection,
and per-page / composition query construction. All orchestration lives
in ``src/api/runtime_wrapper.py``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


COMPOSITION_SLUG = "composition"

# Reserved names users cannot use as page slugs — they collide with
# the shared-shell sub-project's directory.
_RESERVED_PAGE_SLUGS = frozenset({COMPOSITION_SLUG})

# Page slug alphabet mirrors _generate_task_slug: kebab-case, lowercase
# letters + digits + internal hyphens. Keeps the directory layout
# uniform across single-page and multi-page builds.
_SLUG_RE = re.compile(r"[a-z][a-z0-9-]*")

# Prompt must contain one of these phrases to trigger multi-page
# detection. Keeps the guard narrow so a single-page prompt like
# "build a page about Ragnarok" can't accidentally match.
_MULTI_PAGE_CUES = re.compile(
    r"\b("
    r"\d+\s*[-\u2013]?\s*pages?"             # "3-page", "3 pages"
    r"|multi[-\s]?page"                      # "multi-page", "multipage"
    r"|several\s+pages"
    r"|multiple\s+pages"
    r")\b",
    re.IGNORECASE,
)

# Path mention: grabs the app slug from the first out/<app>/ occurrence.
# Mirrors slug_resolver's alphabet.
_OUT_APP_RE = re.compile(
    r"\bout/([a-z0-9][a-z0-9-]*)/?",
    re.IGNORECASE,
)

# Anchor that precedes a page-name list. Accepts the common phrasings
# seen in user prompts: "with home, about, contact", "pages home and
# about and contact", "named home/about/contact", ": home, about, …".
#
# Word boundaries around the keyword anchors prevent "page" from
# matching inside "3-page" (which would swallow the real page list
# further down the prompt). The capture is restricted to kebab-case
# slugs separated by commas, slashes, or "and" so noise like "portfolio
# site at out/portfolio/ with …" can't slip through.
_PAGE_LIST_ANCHOR = re.compile(
    r"(?:\b(?:with|pages?|named|including)\b|:)"
    r"\s+"
    r"([a-z][a-z0-9-]*"
    r"(?:\s*(?:,|/|\s+and\s+)\s*[a-z][a-z0-9-]*)+)",
    re.IGNORECASE,
)

# Stopwords that may slip into the matched list but aren't real page
# slugs — a prompt like "with pages home, about" captures "pages" as
# the first slug; dropping it here keeps the user's intent intact.
_PAGE_STOPWORDS = frozenset({
    "page", "pages", "with", "the", "and", "named", "including",
    "a", "an", "site", "section", "sections",
})


@dataclass(frozen=True)
class PageSpec:
    """One page in a multi-page manifest.

    ``slug`` is the sub-project name — a kebab-case token that also
    names the directory (``out/<app>/<slug>/``) and the output file
    (``<slug>.html``). ``scope`` is a short natural-language description
    of what the page should contain; it's injected into the per-page
    coder prompt verbatim.
    """
    slug: str
    scope: str = ""


@dataclass(frozen=True)
class MultiPageManifest:
    """Manifest for a multi-page build.

    ``app_slug`` is the top-level project directory (``out/<app_slug>/``).
    ``pages`` holds the per-page sub-projects. Composition is always
    added implicitly by the orchestrator — not listed here so the
    ``pages`` list maps 1:1 to user-named pages.
    """
    app_slug: str
    pages: List[PageSpec] = field(default_factory=list)

    def page_slugs(self) -> List[str]:
        return [p.slug for p in self.pages]

    def all_sub_projects(self) -> List[str]:
        """Page slugs + composition, in dispatch order."""
        return [p.slug for p in self.pages] + [COMPOSITION_SLUG]


def _split_page_list(text: str) -> List[str]:
    """Parse 'home, about, and contact' → ['home','about','contact']."""
    text = text.strip().rstrip(".!?")
    # Collapse 'and'-joined tails: "home, about and contact" → csv
    text = re.sub(r"\s+and\s+", ",", text, flags=re.IGNORECASE)
    # Some users write slash-separated: "home/about/contact"
    text = text.replace("/", ",")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    out: List[str] = []
    for part in parts:
        # Keep the first kebab-case token per part; drops decorators
        # like "home page" → "home" or "about-us page" → "about-us".
        m = _SLUG_RE.match(part.lower())
        if not m:
            continue
        slug = m.group(0)
        if slug in _RESERVED_PAGE_SLUGS:
            continue
        if slug in _PAGE_STOPWORDS:
            continue
        out.append(slug)
    # Dedupe while preserving first-seen order.
    seen: set = set()
    unique: List[str] = []
    for s in out:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def detect_multi_page(prompt: str) -> Optional[MultiPageManifest]:
    """Return a manifest when ``prompt`` is an explicit multi-page request.

    Trigger conditions (ALL must hold):
      1. Prompt mentions a multi-page cue (``"3-page"``, ``"multi-page"``,
         ``"several pages"``, etc.).
      2. Prompt contains an ``out/<app>/`` path.
      3. A page-name list of ≥2 kebab-case tokens can be parsed.

    Returns ``None`` when any check fails — the caller should fall
    through to the single-page pipeline. M1 is user-explicit; the
    architect-proposed path is a follow-up (see design doc §7 M1).
    """
    if not prompt:
        return None

    if not _MULTI_PAGE_CUES.search(prompt):
        return None

    app_match = _OUT_APP_RE.search(prompt)
    if not app_match:
        return None
    app_slug = app_match.group(1).lower()

    pages = _extract_pages(prompt)
    if len(pages) < 2:
        return None

    return MultiPageManifest(
        app_slug=app_slug,
        pages=[PageSpec(slug=p) for p in pages],
    )


def _extract_pages(prompt: str) -> List[str]:
    """Find a page-name list in ``prompt`` and return its slugs.

    Prefers the list that appears after the last anchor word (``with``,
    ``pages``, ``named``, ``including``, ``:``). Later matches win so
    corrective phrasing ("not x and y, but home and about") favours the
    user's latest intent, mirroring slug_resolver's "last mention wins"
    convention.
    """
    matches = list(_PAGE_LIST_ANCHOR.finditer(prompt))
    for m in reversed(matches):
        slugs = _split_page_list(m.group(1))
        if len(slugs) >= 2:
            return slugs
    return []


# ── Query builders ──────────────────────────────────────────────────
#
# Each per-page and the composition run dispatches a fresh pipeline via
# PARuntime.add_task. The user_query passed to add_task has to:
#
#   (a) name the nested output path so the planner's task_slug doesn't
#       drift to a keyword-picked top-level slug, and
#   (b) describe the sub-project's narrow scope so the coder doesn't
#       try to rebuild the whole app inside one page file.
#
# M1 keeps the contract trivial: each page is a self-contained HTML file
# that links to sibling pages by relative path, and references the
# composition's stylesheet by a fixed relative path.


def build_page_query(manifest: MultiPageManifest, page: PageSpec) -> str:
    """Construct the per-page coder prompt.

    The prompt names the absolute output path, describes the page's
    scope, and lists the sibling pages so the coder can wire up a
    static nav. Composition's ``style.css`` is referenced by relative
    path even though it doesn't exist yet on the first fan-out pass —
    composition runs after all pages and writes it there; pages load
    it at runtime when a browser opens the composition landing page.
    """
    sub_slug = page.slug
    siblings = [p.slug for p in manifest.pages if p.slug != sub_slug]
    nav_links = ", ".join(
        f"../../{s}/v1/{s}.html" for s in siblings
    ) or "(no sibling pages)"
    scope_line = (
        f"The page is the '{sub_slug}' section of a multi-page "
        f"'{manifest.app_slug}' site."
    )
    if page.scope:
        scope_line = f"{scope_line} Scope: {page.scope}."
    return (
        f"Build a single self-contained HTML page at "
        f"out/{manifest.app_slug}/{sub_slug}/v1/{sub_slug}.html.\n"
        f"\n"
        f"{scope_line}\n"
        f"\n"
        f"Requirements:\n"
        f"- Standalone HTML5 document (doctype + html + head + body).\n"
        f"- Include a small <nav> at the top with links to the sibling "
        f"pages: {nav_links}. The home link (if present) should point "
        f"to ../../{manifest.pages[0].slug}/v1/"
        f"{manifest.pages[0].slug}.html.\n"
        f"- Link the shared stylesheet with "
        f"<link rel=\"stylesheet\" href=\"../../composition/v1/style.css\">. "
        f"The file may not exist yet on the first build — the browser "
        f"will render without it; composition writes it after all pages.\n"
        f"- Add page-specific content appropriate to the '{sub_slug}' "
        f"scope. Keep it concise and readable.\n"
        f"- Do not try to build the other pages — those are handled by "
        f"separate sub-project runs.\n"
    )


def build_composition_query(manifest: MultiPageManifest) -> str:
    """Construct the composition coder prompt.

    Composition owns three artifacts:
      - ``index.html`` — landing page linking to every sibling page.
      - ``style.css``  — shared stylesheet the pages load by relative path.
      - (optionally) a nav fragment the pages could copy in — M1 keeps
        the nav inlined per page, so this is not load-bearing.

    Composition reads the page files as INPUTS; it must NEVER modify
    them. Enforced at the prompt level for M1 (the coder is told
    explicitly). A Read-only tool affordance is a follow-up; see the
    design doc "If the composition step regresses page content" note.
    """
    page_refs = "\n".join(
        f"  - out/{manifest.app_slug}/{p.slug}/v1/{p.slug}.html"
        for p in manifest.pages
    )
    landing_links = "\n".join(
        f"  - ../{p.slug}/v1/{p.slug}.html"
        for p in manifest.pages
    )
    return (
        f"Build the shared composition layer for the multi-page "
        f"'{manifest.app_slug}' site at "
        f"out/{manifest.app_slug}/composition/v1/.\n"
        f"\n"
        f"Write TWO files:\n"
        f"\n"
        f"1. out/{manifest.app_slug}/composition/v1/index.html — the "
        f"landing page. Must be a standalone HTML5 document that links "
        f"to every page in the site:\n"
        f"{landing_links}\n"
        f"   Include the site title and a short intro. Reference the "
        f"shared stylesheet with "
        f"<link rel=\"stylesheet\" href=\"style.css\">.\n"
        f"\n"
        f"2. out/{manifest.app_slug}/composition/v1/style.css — the "
        f"shared stylesheet the page files reference with "
        f"<link rel=\"stylesheet\" "
        f"href=\"../../composition/v1/style.css\">. Provide readable "
        f"typography, a simple nav style, and consistent page "
        f"layout. No frameworks; plain CSS only.\n"
        f"\n"
        f"Page files already exist at:\n"
        f"{page_refs}\n"
        f"These are READ-ONLY inputs. Look at them to understand the "
        f"class names, nav structure, and overall feel — do NOT edit "
        f"them. Any modification to the page files is a contract "
        f"violation for this sub-project.\n"
    )


__all__ = [
    "COMPOSITION_SLUG",
    "PageSpec",
    "MultiPageManifest",
    "detect_multi_page",
    "build_page_query",
    "build_composition_query",
]
