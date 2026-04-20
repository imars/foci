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

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional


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

# Softer "intent" cues — anything that could plausibly be a multi-page
# request, including phrasings that don't carry an explicit count or
# path. Used to gate the LLM-backed proposer (architect-proposed
# decomposition): keyword miss → no LLM call, keeping the cost floor
# at zero for single-page prompts.
#
# Plural `pages` is required for the softer "pages for/about/..."
# branches — "write a page about Ragnarok" is almost always a single
# page and a false-positive here would burn an LLM call on every
# Ragnarok-shaped request.
_MULTI_PAGE_INTENT = re.compile(
    r"\b("
    r"\d+\s*[-\u2013]?\s*pages?"
    r"|multi[-\s]?page"
    r"|several\s+pages"
    r"|multiple\s+pages"
    r"|pages\s+(?:for|about|on|covering|named|called)"
    r"|(?:site|website)\s+(?:with|containing|that\s+has)\s+pages"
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
        f"<link rel=\"stylesheet\" href=\"../../composition/style.css\">. "
        f"That path is an unversioned symlink maintained by the "
        f"composition sub-project — tester-driven retries can bump the "
        f"stylesheet to v2/v3, so pages must not hard-code v1. The "
        f"symlink may not exist on the first build; the browser will "
        f"render without it until composition writes the stylesheet.\n"
        f"- Add page-specific content appropriate to the '{sub_slug}' "
        f"scope. Keep it concise and readable.\n"
        f"- Do not try to build the other pages — those are handled by "
        f"separate sub-project runs.\n"
    )


def build_index_query(manifest: MultiPageManifest) -> str:
    """Construct the coder prompt for the composition ``index.html`` run.

    Composition fan-out is split into two single-file runs (the L2
    coder writes one file per invocation; asking for two files in one
    run silently dropped ``style.css`` in early M1 smokes). This prompt
    covers just the landing page; ``build_style_query`` covers the
    stylesheet. Both run under the same ``composition`` sub-project so
    they land in the same ``v1/`` directory and share the
    per-sub-project observation stream.

    Pages are READ-ONLY inputs — the coder must not rewrite them. See
    the design doc's "If the composition step regresses page content"
    section.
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
        f"Build the landing page for the multi-page "
        f"'{manifest.app_slug}' site at "
        f"out/{manifest.app_slug}/composition/v1/index.html.\n"
        f"\n"
        f"Write ONE file: out/{manifest.app_slug}/composition/v1/"
        f"index.html — a standalone HTML5 document that links to every "
        f"page in the site:\n"
        f"{landing_links}\n"
        f"Include the site title and a short intro. Reference the "
        f"shared stylesheet with "
        f"<link rel=\"stylesheet\" href=\"../style.css\">. That path is "
        f"an unversioned symlink one level up that composition maintains "
        f"— tester retries can bump the stylesheet to v2/v3, so the "
        f"landing page must not hard-code v1. The stylesheet is written "
        f"by a separate run; do NOT write style.css here.\n"
        f"\n"
        f"Page files already exist at:\n"
        f"{page_refs}\n"
        f"These are READ-ONLY inputs. Look at them to understand the "
        f"class names, nav structure, and overall feel — do NOT edit "
        f"them. Any modification to the page files is a contract "
        f"violation for this sub-project.\n"
    )


def build_style_query(manifest: MultiPageManifest) -> str:
    """Construct the coder prompt for the composition ``style.css`` run.

    Runs after ``build_index_query`` — the landing page already exists
    at ``composition/v1/index.html`` and the per-page files at
    ``<page>/v1/<page>.html``. Both are READ-ONLY: the coder reads
    their markup to pick up class names and nav structure but must
    only write ``style.css``.
    """
    page_refs = "\n".join(
        f"  - out/{manifest.app_slug}/{p.slug}/v1/{p.slug}.html"
        for p in manifest.pages
    )
    return (
        f"Build the shared stylesheet for the multi-page "
        f"'{manifest.app_slug}' site at "
        f"out/{manifest.app_slug}/composition/v1/style.css.\n"
        f"\n"
        f"Write ONE file: out/{manifest.app_slug}/composition/v1/"
        f"style.css — a plain CSS stylesheet (no frameworks, no "
        f"preprocessors) with readable typography, a simple nav style, "
        f"and a consistent page layout. The page files reference this "
        f"stylesheet with "
        f"<link rel=\"stylesheet\" "
        f"href=\"../../composition/style.css\">; the landing page "
        f"references it with <link rel=\"stylesheet\" "
        f"href=\"../style.css\">. Both paths resolve through the "
        f"unversioned symlink at out/<app>/composition/style.css.\n"
        f"\n"
        f"Existing files (READ-ONLY inputs — do NOT edit them; any "
        f"modification is a contract violation for this sub-project):\n"
        f"  - out/{manifest.app_slug}/composition/v1/index.html "
        f"(landing page, already written)\n"
        f"{page_refs}\n"
        f"Read them to pick up the class names and nav structure the "
        f"stylesheet needs to cover.\n"
    )


# ── Architect-proposed decomposition ────────────────────────────────
#
# When a prompt has multi-page intent but no explicit `out/<app>/` +
# page list, an LLM call proposes a manifest. Design doc §7 M1 lists
# this as optional ("if architect-driven decomposition proves fiddly,
# ship the explicit path alone"). Follow-up to the explicit path
# shipped in PR #370.


# Full-slug regex used for proposer validation. Differs from _SLUG_RE
# (which is `.match`-style, stopping at the first non-alphanum) by
# anchoring on both ends so a proposed slug can't sneak trailing
# whitespace or commentary past validation.
_FULL_SLUG_RE = re.compile(r"^[a-z][a-z0-9-]*$")


_PROPOSE_MANIFEST_PROMPT = """\
The user wants to build a multi-page static website. Propose a manifest.

Rules:
- Output ONLY valid JSON, no markdown, no commentary.
- Shape: {{"app_slug": "<kebab-case>", "pages": [{{"slug": "<kebab-case>", "scope": "<one-line description>"}}, ...]}}
- app_slug: 1-3 words, lowercase, kebab-case. No version suffix.
- pages: between 2 and 6 entries. slug = 1-2 words, lowercase, kebab-case. Do NOT use "composition" (reserved). Do NOT duplicate slugs.
- scope: one-line concrete description of that page's content.
- If the request is NOT a multi-page site, respond: {{"app_slug": null, "pages": []}}

User request:
{prompt}

JSON:
"""


def has_multi_page_intent(prompt: Optional[str]) -> bool:
    """True when ``prompt`` contains a multi-page intent phrase.

    Cheap keyword gate — no LLM, no disk. The caller uses this to
    decide whether to pay for a proposer LLM call after
    ``detect_multi_page`` returns None.
    """
    return bool(prompt and _MULTI_PAGE_INTENT.search(prompt))


def _parse_proposer_response(raw: str) -> Optional[Any]:
    """Parse an LLM proposer response into a dict, tolerantly.

    Handles markdown fences ("```json\\n{...}\\n```") and mixed text
    that embeds a JSON object. Returns None when no JSON can be
    extracted — the caller falls through to the single-page path.
    """
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return None


def propose_multi_page_manifest(prompt: str,
                                  llm: Any) -> Optional[MultiPageManifest]:
    """Ask an LLM to propose a manifest from a fuzzy multi-page prompt.

    Returns ``None`` when the LLM is unavailable, fails to produce
    parseable JSON, declines (``app_slug=null``), or the proposal
    fails validation (fewer than 2 pages, illegal slug shape,
    collides with the reserved composition slug). Silent on error —
    the caller's contract is "fall through to single-page pipeline".
    """
    if llm is None or not prompt:
        return None
    full_prompt = _PROPOSE_MANIFEST_PROMPT.format(prompt=prompt)
    try:
        response = llm.invoke(full_prompt)
    except Exception as exc:
        print(f"⚠️ [multipage] proposer LLM failed: {exc}")
        return None
    raw = getattr(response, "content", None)
    if raw is None:
        raw = str(response)
    data = _parse_proposer_response(str(raw))
    if not isinstance(data, dict):
        return None
    app_slug = data.get("app_slug")
    pages_raw = data.get("pages") or []
    if not isinstance(app_slug, str) or not _FULL_SLUG_RE.match(app_slug):
        return None
    if not isinstance(pages_raw, list):
        return None
    pages: List[PageSpec] = []
    seen: set = set()
    for item in pages_raw:
        if not isinstance(item, dict):
            continue
        slug_raw = item.get("slug")
        if not isinstance(slug_raw, str):
            continue
        slug = slug_raw.strip().lower()
        if not _FULL_SLUG_RE.match(slug):
            continue
        if slug in _RESERVED_PAGE_SLUGS:
            continue
        if slug in _PAGE_STOPWORDS:
            continue
        if slug in seen:
            continue
        seen.add(slug)
        scope_raw = item.get("scope") or ""
        scope = str(scope_raw).strip()[:200]
        pages.append(PageSpec(slug=slug, scope=scope))
    if len(pages) < 2:
        return None
    return MultiPageManifest(app_slug=app_slug, pages=pages)


__all__ = [
    "COMPOSITION_SLUG",
    "PageSpec",
    "MultiPageManifest",
    "detect_multi_page",
    "has_multi_page_intent",
    "propose_multi_page_manifest",
    "build_page_query",
    "build_index_query",
    "build_style_query",
]
