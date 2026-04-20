"""Slug-aware path resolver for paths under out/.

Context: `_generate_task_slug` in pa_runtime.py emits kebab-case slugs
like `pomodoro-timer-v1`. Users colloquially reference the project as
`out/pomodoro/...`. The safe read-only tools bound to Loki's LLM
(safe_list_files / safe_read_file in llm_provider.py) took those
mentions at face value, hit an empty dir, and left Loki confused
about where its own build landed.

This module resolves user-mentioned paths under `out/` against the
real set of slug directories. When the literal path misses, it
fuzzy-matches the first path segment against `out/*/` subdirectories
and prefers the most recently modified candidate. When it rewrites,
it returns a short note so the caller can surface the correction
rather than silently swapping paths.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


# Matches an `out/<slug>` reference inside a user prompt. The slug
# follows the same alphabet as `_generate_task_slug` emits: lowercase
# letters, digits, and internal hyphens. Group 2 captures whether the
# mention has a trailing path segment (`/v1/foo.html`) — used to
# distinguish a bare mention (possibly a typo) from an aspirational
# full path (explicit build-target naming).
_OUT_PATH_RE = re.compile(
    r"\bout/([a-z0-9][a-z0-9-]*)(/[^\s)>\"'`]*)?(?=[\s)>\"'`]|$)"
)

# Matches `out/<app>/<sub>/[v<N>/]<file>` where <sub> is NOT a `v<digits>`
# version segment. Group names mirror the sub-project design note §4.
# The `(?!v\d+)` lookahead is what distinguishes a sub-project from a
# top-level versioned build: `out/foo/v1/foo.html` is top-level
# (no sub-project); `out/foo/display-tex/v1/display-tex.html` is nested.
_SUB_PATH_RE = re.compile(
    r"\bout/"
    r"(?P<app>[a-z0-9][a-z0-9-]*)/"
    r"(?!v\d+(?:/|\b))"
    r"(?P<sub>[a-z0-9][a-z0-9-]*)/"
    r"(?:v(?P<version>\d+)/)?"
    r"(?P<basename>[^\s)>\"'`/]+)"
)


def extract_pinned_slug(prompt: str,
                        out_root: Path = Path("out")) -> str:
    """Return a slug the user named via an ``out/<slug>/...`` path.

    The slug picker in ``pa_runtime._generate_task_slug`` is stateless —
    it asks an LLM to kebab-case the current prompt. Corrective
    conversational turns ("that landed in the wrong place, the file is
    at out/equation-solver/v1/...") have different keyword density than
    the original build, so the LLM picks a fresh slug and the pipeline
    creates a new project instead of editing the existing one.

    When the prompt explicitly names a path under ``out/``, that
    mention is authoritative. A mention pins the slug if EITHER:
      (a) the named directory already exists under ``out_root`` (the
          user is referring back to a prior build), OR
      (b) the mention includes a trailing path segment like
          ``out/equation-solver/v1/equation-solver.html`` (the user is
          explicitly naming a build target, even on the first build —
          regression fix for the T3 finding where the slug LLM ignored
          the user's path and picked keywords from the surrounding
          text instead).

    A bare mention (``out/foo``) without a trailing segment only pins
    when (a) holds, so a passing typo cannot lock in a new slug.

    Multiple valid mentions → the last one wins. Corrective prompts
    name the wrong target first ("you put it in X") and the right
    target last ("I want it in Y").
    """
    if not prompt:
        return ""
    matches = [(m.group(1), bool(m.group(2) and m.group(2) != "/"))
               for m in _OUT_PATH_RE.finditer(prompt)]
    if not matches:
        return ""
    root_exists = out_root.is_dir()
    for slug, has_tail in reversed(matches):
        if root_exists and (out_root / slug).is_dir():
            return slug
        if has_tail:
            return slug
    return ""


@dataclass
class PinnedFile:
    """A nested `out/<app>/<sub>/…` reference extracted from a prompt.

    Returned by ``extract_pinned_file``. The four fields are independent
    dimensions of the path template described in
    ``docs/design/sub_project_routing.md`` §3:

      out / app / sub / f"v{version}" / basename

    ``version`` is optional because the user may or may not name a
    specific version. ``existed`` records whether the full path
    resolved to a real file on disk at extraction time — the caller
    uses this as the "is the user pointing at a prior build?" signal.
    """
    app: str
    sub: str
    version: Optional[int]
    basename: str
    existed: bool


def extract_pinned_file(prompt: str,
                        out_root: Path = Path("out")) -> Optional[PinnedFile]:
    """Return the nested `out/<app>/<sub>/…` reference in ``prompt``.

    Extends ``extract_pinned_slug`` one segment deeper so a prompt like
    ``In out/equation-solver/display-tex/v1/display-tex.html, change X``
    resolves to ``(app="equation-solver", sub="display-tex",
    version=1, basename="display-tex.html")`` — enabling the coder to
    edit the nested file in place rather than rebuilding the top-level
    app. See ``docs/design/sub_project_routing.md`` §4.

    Returns ``None`` when the prompt names no sub-project path, or when
    the only match is a prose false-positive (the full path must exist
    on disk). Top-level references like ``out/foo/v1/foo.html`` are
    deliberately not matched — the ``(?!v\\d+)`` guard in
    ``_SUB_PATH_RE`` keeps those in the single-segment regime handled
    by ``extract_pinned_slug``.

    Later matches win on multi-mention prompts, mirroring
    ``extract_pinned_slug``'s corrective-prompt handling.
    """
    if not prompt:
        return None
    matches = list(_SUB_PATH_RE.finditer(prompt))
    if not matches:
        return None
    for m in reversed(matches):
        app = m.group("app")
        sub = m.group("sub")
        raw_version = m.group("version")
        version = int(raw_version) if raw_version else None
        basename = m.group("basename")
        # Build the candidate path and check existence. A match that
        # doesn't resolve to a real file is almost certainly prose
        # (stack trace quotes, documentation snippets) rather than a
        # fix directive — skip it so the slug picker can do its thing.
        candidate = out_root / app / sub
        if version is not None:
            candidate = candidate / f"v{version}" / basename
        else:
            candidate = candidate / basename
        existed = candidate.is_file()
        if existed:
            return PinnedFile(app=app, sub=sub, version=version,
                              basename=basename, existed=True)
    return None


# Matches an explicit filename mention in a user prompt, e.g.
# "named display-tex.html", "called foo.py", "save as bar.html",
# "filename: app.js", "output file index.html". The marker word is
# required — a bare filename token ("a foo.html file") doesn't pin,
# because the slug picker is already decent at handling topic-level
# prompts; we only override when the user *explicitly* names a file.
#
# Group ``name`` captures ``<stem>.<ext>``. The extension alphabet is
# deliberately narrow (ASCII letters + digits, 1–5 chars) to keep
# prose like "version 1.0" or "E=mc^2" from matching; the caller
# additionally validates against the source-extension allowlist.
_FILENAME_MENTION_RE = re.compile(
    r"""(?ix)
    \b(?:
        named
      | called
      | save\s+as
      | output\s+file(?:name)?
      | file(?:name)?\s*[:=]
    )
    \s+
    ["'`]?
    (?P<name>[A-Za-z0-9][A-Za-z0-9._-]*\.[A-Za-z][A-Za-z0-9]{0,4})
    ["'`]?
    """
)


def extract_pinned_filename(prompt: str) -> str:
    """Return a filename the user explicitly named in ``prompt``.

    Complements ``extract_pinned_file`` (which requires an existing
    nested ``out/<app>/<sub>/…`` path on disk) with a lighter-weight
    extractor for first-time builds: when the user says "build an
    HTML file named display-tex.html", pin ``display-tex.html`` as
    the target basename even though the slug picker would otherwise
    derive ``<task-slug>.html``.

    Returns the basename only (no path components). The caller is
    responsible for combining it with the slug-derived directory.

    Gates:
      - Marker word is required (``named`` / ``called`` / ``save as``
        / ``filename:`` / ``output file``). A bare token in prose does
        not trigger this path.
      - Extension must be in the source-extension allowlist from
        ``llm_utils.is_source_extension``. Rejects prose matches like
        "v1.0" (no marker anyway) and unknown extensions.
      - Captured name must not contain path separators — nested-path
        references are the domain of ``extract_pinned_file``.
      - Multiple matches → last mention wins, mirroring
        ``extract_pinned_slug``'s corrective-prompt handling.

    Returns ``""`` when no valid match is found.
    """
    if not prompt:
        return ""
    from src.utils.llm_utils import is_source_extension
    matches = list(_FILENAME_MENTION_RE.finditer(prompt))
    if not matches:
        return ""
    for m in reversed(matches):
        name = m.group("name")
        # Reject any form of path traversal / separator. The regex
        # alphabet already excludes ``/`` and ``\``, but this is belt
        # and braces against regex drift.
        if "/" in name or "\\" in name or ".." in name:
            continue
        dot = name.rfind(".")
        if dot <= 0 or dot >= len(name) - 1:
            continue
        ext = name[dot:].lower()
        if not is_source_extension(ext):
            continue
        return name
    return ""


def versioned_dir(task_slug: str,
                  sub_project: Optional[str],
                  version: int,
                  out_root: str = "out") -> str:
    """Return the string form of ``out/<task_slug>/<sub?>/v<N>``.

    Single source of truth for the versioned-directory path template
    used by pa_runtime and coder write/read sites. The sub-project
    segment is inserted between the app slug and the version dir;
    absent a sub-project, the layout is identical to the pre-M3
    ``out/<slug>/v<N>`` convention. See
    ``docs/design/sub_project_routing.md`` §3.
    """
    parts = [out_root]
    if task_slug:
        parts.append(task_slug)
    if sub_project:
        parts.append(sub_project)
    parts.append(f"v{version}")
    return "/".join(parts)


def project_dir(task_slug: str,
                sub_project: Optional[str],
                out_root: str = "out") -> str:
    """Return ``out/<task_slug>/<sub?>`` — the unversioned project root.

    Used for symlinks and git-commit scope: the "latest" symlink and
    per-project commit live at the project root, one level above the
    ``v<N>`` version dirs.
    """
    parts = [out_root]
    if task_slug:
        parts.append(task_slug)
    if sub_project:
        parts.append(sub_project)
    return "/".join(parts)


@dataclass
class ResolvedPath:
    path: Path
    original: str
    corrected: bool
    correction_note: str = ""


def _candidate_score(mentioned_basename: str, slug: str) -> float:
    """Score a slug against a mentioned basename on a token-overlap basis.

    Semantics:
      - exact match → 1.0
      - every mentioned token appears in the slug (full coverage) → 0.8
        (all "this slug contains what the user said" hits tie here so
        mtime decides between them — the point of the bug fix)
      - partial overlap → scaled by coverage
      - no overlap → 0.0
    """
    mb = mentioned_basename.lower().strip("-_/ ")
    slug = slug.lower()
    if not mb or not slug:
        return 0.0
    if slug == mb:
        return 1.0
    mb_tokens = {t for t in mb.replace("_", "-").split("-") if t}
    slug_tokens = {t for t in slug.split("-") if t}
    if not mb_tokens or not slug_tokens:
        return 0.0
    overlap = mb_tokens & slug_tokens
    if not overlap:
        return 0.0
    coverage = len(overlap) / len(mb_tokens)
    if coverage >= 1.0:
        return 0.8
    return 0.5 * coverage


def _split_mention(mentioned: str, out_root: Path) -> Tuple[str, Path]:
    """Return (mentioned_slug, tail_path) from a user-supplied path.

    Accepts both "out/<slug>/rest" and bare "<slug>/rest" forms.
    """
    parts = Path(mentioned).parts
    if not parts:
        return "", Path()
    if parts[0] == out_root.name:
        if len(parts) < 2:
            return "", Path()
        return parts[1], Path(*parts[2:]) if len(parts) > 2 else Path()
    return parts[0], Path(*parts[1:]) if len(parts) > 1 else Path()


def resolve_out_path(mentioned: str,
                     out_root: Path = Path("out"),
                     preferred_slug: str = "") -> ResolvedPath:
    """Resolve a user-mentioned path under ``out/``.

    - If the literal path exists, return it unchanged.
    - Else, fuzzy-match the mentioned slug against ``out/*/`` and pick
      the best scoring candidate; tie-break on most recent mtime.
    - ``preferred_slug`` (e.g. the session's last task_slug) wins any
      tie when its score is within a small epsilon of the best — this
      keeps "show me X" coherent with the immediately preceding build.
    """
    mentioned = (mentioned or "").strip()
    if not mentioned:
        return ResolvedPath(path=Path(mentioned), original=mentioned,
                            corrected=False)

    literal = Path(mentioned)
    if literal.exists():
        return ResolvedPath(path=literal, original=mentioned,
                            corrected=False)

    mentioned_slug, tail = _split_mention(mentioned, out_root)
    if not mentioned_slug or not out_root.is_dir():
        return ResolvedPath(path=literal, original=mentioned,
                            corrected=False)

    candidates: List[Tuple[float, float, Path]] = []
    for entry in out_root.iterdir():
        if not entry.is_dir():
            continue
        score = _candidate_score(mentioned_slug, entry.name)
        if score <= 0:
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        # Preferred-slug bonus: small, so it only breaks near-ties.
        if preferred_slug and entry.name == preferred_slug:
            score += 0.05
        candidates.append((score, mtime, entry))

    if not candidates:
        return ResolvedPath(path=literal, original=mentioned,
                            corrected=False)

    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    best_dir = candidates[0][2]
    if best_dir.name == mentioned_slug:
        resolved = out_root / best_dir.name / tail
        return ResolvedPath(path=resolved, original=mentioned,
                            corrected=False)

    resolved = out_root / best_dir.name / tail
    note = (
        f"(you mentioned {mentioned}, resolved to {resolved} — "
        f"most recent '{mentioned_slug}' build)"
    )
    return ResolvedPath(path=resolved, original=mentioned,
                        corrected=True, correction_note=note)
