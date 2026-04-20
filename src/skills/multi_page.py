"""Multi-page site manifest detection (per_concept_sub_projects M1).

M1 is the file-level decomposition case: each page is a sub-project
and a composition step assembles the landing shell. Page boundaries
are unambiguous (unlike concept boundaries inside one page), so
detection here is a narrow regex pass over the user's prompt — no LLM
call, no architect trip.

Trigger shape (user-explicit only for M1 — architect-proposed is a
follow-up):

    build a 3-page site: home, about, contact at out/portfolio/
    build a 3-page portfolio site at out/portfolio/ with home, about, contact
    build a multi-page site at out/foo/ with alpha, beta, gamma

All of the above resolve to the same manifest: app_slug=portfolio (or
foo), pages=[home, about, contact] (or [alpha, beta, gamma]).

Design constraints kept narrow so false positives stay rare:

  1. An ``out/<slug>/`` anchor MUST be present. The whole point of the
     pattern is that the user is naming a concrete output tree.
  2. A comma-separated page list MUST be present. Without it we can't
     populate the manifest and shouldn't guess.
  3. Either a number like ``3-page`` OR a ``multi-page`` keyword must
     appear. Prompts that just list commas ("home, about, contact")
     without the multi-page framing stay single-pipeline.

When the regex pass returns None, the caller falls back to the normal
single-pipeline dispatch path. This keeps M1 strictly additive — no
existing behaviour changes for any prompt that doesn't hit all three
guards.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


_PAGE_COUNT_RE = re.compile(r"\b(\d+)\s*[- ]?\s*page\b", re.IGNORECASE)
_OUT_APP_RE = re.compile(r"\bout/([a-z0-9][a-z0-9-]*)/?", re.IGNORECASE)
# Anchors the page list on a keyword so we don't pick up random
# comma-separated phrases elsewhere in the prompt. `:` / `with` /
# `containing` / `including` / `pages` are the natural lead-ins.
_PAGE_LIST_RE = re.compile(
    r"(?:with|pages?[:\s]|containing|including|named|:)\s*"
    r"((?:[a-z][a-z0-9-]*)(?:\s*,\s*(?:and\s+)?[a-z][a-z0-9-]*){1,})",
    re.IGNORECASE,
)
_MULTIPAGE_KEYWORDS = (
    "multi-page", "multi page", "multipage",
    "several pages", "multiple pages",
)

# Words that sometimes slip into the comma list but aren't page slugs.
_FILLER_TOKENS = {"site", "app", "page", "pages", "and", "with", "the"}


@dataclass
class PageSpec:
    """One page in a multi-page manifest.

    ``slug`` is the sub-project segment (``out/<app>/<slug>/v{N}/``).
    ``filename`` defaults to ``{slug}.html`` — acceptable per M1 since
    every page is a standalone HTML file and multi-file pages are out
    of scope.
    """
    slug: str
    scope: str = ""
    filename: str = ""

    def __post_init__(self) -> None:
        if not self.filename:
            self.filename = f"{self.slug}.html"
        if not self.scope:
            self.scope = f"the {self.slug} page of the site"


@dataclass
class MultiPageManifest:
    """Parsed manifest for a multi-page M1 build.

    Kept plain — no inheritance, no dependency-graph slots. The
    orchestrator iterates ``pages`` then fires ``composition_spec`` once.
    """
    app_slug: str
    pages: List[PageSpec]
    composition_slug: str = "composition"
    composition_filename: str = "index.html"
    raw_prompt: str = ""

    @property
    def composition_spec(self) -> PageSpec:
        return PageSpec(
            slug=self.composition_slug,
            filename=self.composition_filename,
            scope=(
                f"landing page + shared nav for the {self.app_slug} site, "
                f"links out to each page"
            ),
        )

    def all_sub_projects(self) -> List[str]:
        return [p.slug for p in self.pages] + [self.composition_slug]


def _tokenize_page_list(raw: str) -> List[str]:
    """Split a captured comma list into clean slug tokens.

    Handles "home, about, contact", "home, about, and contact", and
    "home,about ,contact" uniformly. Filters filler words that tend to
    bleed in from the surrounding prose.
    """
    tokens: List[str] = []
    for chunk in raw.split(","):
        t = chunk.strip()
        if t.lower().startswith("and "):
            t = t[4:].strip()
        t = t.lower()
        if not t:
            continue
        if t in _FILLER_TOKENS:
            continue
        if not re.fullmatch(r"[a-z][a-z0-9-]*", t):
            continue
        tokens.append(t)
    # Dedup while preserving order — repeated names don't create two
    # sub-projects; they collapse.
    seen: set = set()
    out: List[str] = []
    for t in tokens:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def detect_multi_page_intent(prompt: str) -> Optional[MultiPageManifest]:
    """Return a ``MultiPageManifest`` when the prompt fits the M1 pattern.

    Returns ``None`` for prompts that don't qualify — the caller falls
    back to the normal single-pipeline dispatch, so this function is
    safe to call on every prompt without side effects.
    """
    if not prompt or len(prompt) > 4000:
        return None

    low = prompt.lower()

    count_match = _PAGE_COUNT_RE.search(prompt)
    page_count: Optional[int] = None
    if count_match:
        try:
            page_count = int(count_match.group(1))
        except ValueError:
            page_count = None

    has_multipage_kw = any(kw in low for kw in _MULTIPAGE_KEYWORDS)
    has_page_count = page_count is not None and page_count >= 2

    if not has_multipage_kw and not has_page_count:
        return None

    app_match = _OUT_APP_RE.search(prompt)
    if not app_match:
        return None
    app_slug = app_match.group(1).lower()

    list_match = _PAGE_LIST_RE.search(prompt)
    if not list_match:
        return None

    tokens = _tokenize_page_list(list_match.group(1))
    # Strip the app_slug itself if the user happened to include it
    # ("out/portfolio with portfolio, home, about" is a malformed but
    # plausible typo — drop portfolio, keep the rest).
    tokens = [t for t in tokens if t != app_slug]

    if len(tokens) < 2:
        return None

    # If an explicit count was given, require it to be in the
    # neighbourhood of the list length. Drifting by more than one is
    # a signal the regex picked up the wrong list.
    if page_count is not None and abs(page_count - len(tokens)) > 1:
        return None

    pages = [PageSpec(slug=t) for t in tokens]
    return MultiPageManifest(
        app_slug=app_slug,
        pages=pages,
        raw_prompt=prompt,
    )


def build_page_query(
    manifest: MultiPageManifest,
    page: PageSpec,
) -> str:
    """Compose the per-page pipeline prompt.

    The coder receives this as ``user_query``; it names the target
    path explicitly and enumerates sibling pages so the nav links
    between pages resolve to real files. Keeps inline styling
    acceptable for M1 (shared CSS is composition-step work — and
    the composition step is a single-file index.html for M1 anyway).
    """
    sibling_links = [
        f"  - ../{p.slug}/v1/{p.filename}"
        for p in manifest.pages if p.slug != page.slug
    ]
    sibling_block = "\n".join(sibling_links) if sibling_links else "  (none)"
    original = (manifest.raw_prompt or "").strip()
    prompt_parts = [
        f"Build a standalone HTML page for the '{page.slug}' sub-project "
        f"of the '{manifest.app_slug}' multi-page site.",
        f"Target file path: "
        f"out/{manifest.app_slug}/{page.slug}/v1/{page.filename}",
        f"Scope for this page: {page.scope}.",
        "Other pages in the site (link to them with relative paths):",
        sibling_block,
        "Include a small nav bar at the top with links to each sibling "
        "page (use relative href values like `../about/v1/about.html`). "
        "Inline styles are fine — shared CSS is the composition step's "
        "job and will land separately.",
    ]
    if original:
        prompt_parts.append(
            f"Original user request for context: {original[:400]}"
        )
    return "\n\n".join(prompt_parts)


def build_composition_query(manifest: MultiPageManifest) -> str:
    """Compose the final composition-step pipeline prompt.

    Reads the page files (already on disk after the per-page runs) via
    explicit path references in the prompt body. The coder should NOT
    modify the page files — the contract the spawn prompt calls out in
    §5 is "composition reads pages, never writes to them". M1 keeps
    the composition single-file (``index.html`` with inline CSS +
    links) because the current pipeline writes one file per run.
    """
    page_lines = [
        f"  - {p.slug}: out/{manifest.app_slug}/{p.slug}/v1/{p.filename}"
        for p in manifest.pages
    ]
    pages_block = "\n".join(page_lines)
    original = (manifest.raw_prompt or "").strip()
    prompt_parts = [
        f"Build the landing page for the '{manifest.app_slug}' "
        f"multi-page site.",
        f"Target file path: "
        f"out/{manifest.app_slug}/composition/v1/"
        f"{manifest.composition_filename}",
        "This page is a standalone HTML document that links to each "
        "of the following pages (do NOT modify these files — they "
        "already exist):",
        pages_block,
        "Include a visible navigation section with relative links "
        f"(e.g. `../home/v1/home.html`) so opening the landing page "
        "in the browser gives the user a clear entry into each "
        "sub-page. Inline CSS is fine for M1 — keep the whole thing "
        "in one HTML file.",
        "Add a brief one-line description next to each page link "
        "describing what that page contains.",
    ]
    if original:
        prompt_parts.append(
            f"Original user request for context: {original[:400]}"
        )
    return "\n\n".join(prompt_parts)
