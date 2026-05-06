"""Loki planner-callable tools.

Lets the Loki planner read and (with proactivity gating) write files
without spawning a full agent — the equivalent of Claude Code's
Read/Grep/Glob/Edit/Write, scoped to the project root.

Read tools (_TOOLS): execute synchronously inside the lookup loop, always
safe, no side-effects.

Write tools (_WRITE_TOOLS): VALIDATE inside the loop (compute diff, check
constraints) but NEVER apply. Application is handled by the runtime after
the loop exits, gated by proactivity level:
  p0  — writes rejected entirely (chat-only mode)
  p1  — diff shown to user, stored as pending, applied on next affirmation
  p2+ — applied immediately with a signal-bus audit entry
"""
from __future__ import annotations

import difflib
import fnmatch
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


# Hard caps — the local L1 LLM can over-request, so the runtime enforces
# limits regardless of what arguments come back from the planner.
MAX_READ_LINES = 500
MAX_GREP_MATCHES = 100
MAX_GLOB_PATHS = 100
MAX_LIST_ENTRIES = 100
SUBPROCESS_TIMEOUT_S = 3.0

# Write-tool caps
MAX_WRITE_BYTES = 100_000          # ~100 KB per write_file call
MAX_NEW_FILE_PREVIEW_LINES = 30   # lines shown in diff for brand-new files

# Files that must never be written even when proactivity allows it.
# Filename-pattern blocklist (matches the basename only).
_SENSITIVE_PATTERNS = (
    ".env", ".env.*",
    "*.key", "*.pem", "*.p12", "*.pfx", "*.crt", "*.cer",
    "*secret*", "*credential*", "*password*", "*token*", "*private*",
)
# Path-prefix blocklist (matches anything inside these directories,
# checked relative to the project root). Adds defence beyond the
# filename blocklist for places where ANY write is dangerous regardless
# of the filename: git hooks/refs run code on every git op; CI workflow
# files run with the user's GitHub credentials; SSH config governs
# remote auth. A confused L1 emitting `write_file` against `.git/hooks/
# pre-commit` would install a hook that fires on the next commit, so
# this rejection is non-negotiable.
_BLOCKED_PATH_PREFIXES = (
    ".git/", ".github/workflows/", ".ssh/",
    "node_modules/.bin/",
)


def _project_root() -> Path:
    return Path.cwd().resolve()


def _is_sensitive(target: Path) -> bool:
    """True if `target` matches the filename or path-prefix blocklist."""
    name = target.name.lower()
    if any(fnmatch.fnmatch(name, p) for p in _SENSITIVE_PATTERNS):
        return True
    try:
        rel = str(target.resolve().relative_to(_project_root()))
    except ValueError:
        # Outside project root — `_scope` will reject it; treat as sensitive
        # here too so a caller that bypasses _scope still gets the guard.
        return True
    rel_norm = rel.replace("\\", "/")
    return any(rel_norm.startswith(prefix) for prefix in _BLOCKED_PATH_PREFIXES)


def _compute_diff(path: str, old: str, new: str) -> str:
    lines = list(difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    ))
    return "".join(lines)


def _scope(path: str) -> Optional[Path]:
    """Resolve `path` and reject anything outside the project root."""
    try:
        root = _project_root()
        target = (root / path).resolve() if not Path(path).is_absolute() \
            else Path(path).resolve()
        target.relative_to(root)
        return target
    except (ValueError, OSError):
        return None


def read_file(path: str, max_lines: int = MAX_READ_LINES,
              offset: int = 0) -> Dict[str, Any]:
    """Read a text file.

    Always returns `total_lines` so the planner can answer line-count
    questions without re-reading; `lines` holds `max_lines` lines
    starting at `offset` (0-based, capped at MAX_READ_LINES) and
    `truncated` flags whether content was elided.

    Use `offset` to page through large files across lookup rounds
    without re-reading the beginning.
    """
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if not target.exists():
        return {"error": f"path '{path}' does not exist"}
    if not target.is_file():
        return {"error": f"path '{path}' is not a file"}
    cap = min(max_lines, MAX_READ_LINES)
    offset = max(0, int(offset))
    try:
        lines: List[str] = []
        total = 0
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                total += 1
                if offset <= i < offset + cap:
                    lines.append(line.rstrip("\n"))
        return {
            "path": str(target.relative_to(_project_root())),
            "offset": offset,
            "lines": lines,
            "total_lines": total,
            "truncated": (offset + cap) < total,
        }
    except Exception as exc:
        return {"error": f"read failed: {type(exc).__name__}: {exc}"}


def grep(pattern: str, path: str = ".",
         max_matches: int = MAX_GREP_MATCHES) -> Dict[str, Any]:
    """Search files for a regex pattern. Uses ripgrep if available."""
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if not target.exists():
        return {"error": f"path '{path}' does not exist"}
    cap = min(max_matches, MAX_GREP_MATCHES)
    rg = shutil.which("rg")
    if rg is None:
        return {"error": "ripgrep (rg) not installed"}
    try:
        proc = subprocess.run(
            [rg, "--no-heading", "--with-filename", "--line-number",
             "--max-count", str(cap), "--", pattern, str(target)],
            capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {"error": "grep timed out"}
    matches: List[Dict[str, Any]] = []
    root = _project_root()
    for line in proc.stdout.splitlines():
        if len(matches) >= cap:
            break
        # rg format: path:lineno:content
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        try:
            rel = str(Path(parts[0]).resolve().relative_to(root))
        except ValueError:
            rel = parts[0]
        matches.append({"path": rel, "line": int(parts[1]),
                        "text": parts[2][:300]})
    return {"matches": matches, "truncated": len(matches) >= cap}


def glob(pattern: str) -> Dict[str, Any]:
    """List paths matching a glob pattern, relative to the project root."""
    root = _project_root()
    try:
        all_paths = sorted(root.glob(pattern))
    except Exception as exc:
        return {"error": f"glob failed: {type(exc).__name__}: {exc}"}
    paths: List[str] = []
    for p in all_paths:
        if len(paths) >= MAX_GLOB_PATHS:
            break
        try:
            paths.append(str(p.relative_to(root)))
        except ValueError:
            continue
    return {"paths": paths, "truncated": len(all_paths) > MAX_GLOB_PATHS}


def list_dir(path: str = ".") -> Dict[str, Any]:
    """List entries in a directory."""
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if not target.exists():
        return {"error": f"path '{path}' does not exist"}
    if not target.is_dir():
        return {"error": f"path '{path}' is not a directory"}
    entries: List[Dict[str, str]] = []
    try:
        for entry in sorted(target.iterdir(), key=lambda e: e.name):
            if len(entries) >= MAX_LIST_ENTRIES:
                break
            entries.append({
                "name": entry.name,
                "kind": "dir" if entry.is_dir() else "file",
            })
    except Exception as exc:
        return {"error": f"list failed: {type(exc).__name__}: {exc}"}
    return {"path": str(target.relative_to(_project_root())) or ".",
            "entries": entries}


# ── Web tools — direct external read, bypassing the researcher agent ──────
# Phase 3: gives the L1 planner inline access to web search + page fetch
# without dispatching the researcher agent. For deep multi-step research
# the researcher pipeline is still the right path; these are for "look
# this URL up" / "search for X" turns where a full agent round-trip is
# overkill. Routes through the existing WebSearchSkill so engine
# fallback, caching, and health tracking are reused.

MAX_WEB_SEARCH_RESULTS = 8       # cap per call
MAX_WEB_FETCH_CHARS = 8_000      # excerpt cap for web_fetch result


def web_search(query: str, max_results: int = 5,
               timelimit: Optional[str] = None) -> Dict[str, Any]:
    """Web search across the configured engines (DuckDuckGo by default).

    Returns {"query": ..., "results": [{title, url, snippet}, ...],
    "engine": ..., "count": N}. Capped at MAX_WEB_SEARCH_RESULTS.

    `timelimit`: "d" (day), "w" (week), "m" (month), "y" (year), or None
    for any time. The underlying skill handles engine selection and
    fallback; we just slim the result shape for the L1's prompt budget.
    """
    if not query or not query.strip():
        return {"error": "web_search: empty query"}
    cap = max(1, min(int(max_results or 5), MAX_WEB_SEARCH_RESULTS))
    try:
        from src.skills.web_search_skill import get_web_search_skill
        skill = get_web_search_skill()
        raw = skill.search(query.strip(), max_results=cap, timelimit=timelimit)
    except Exception as exc:
        return {"error": f"web_search failed: {type(exc).__name__}: {exc}"}
    results = []
    for r in raw or []:
        results.append({
            "title": str(r.get("title", ""))[:200],
            "url": str(r.get("url", "")),
            "snippet": str(r.get("snippet", ""))[:400],
        })
    return {"query": query.strip(), "results": results, "count": len(results)}


def web_fetch(url: str, max_chars: int = MAX_WEB_FETCH_CHARS) -> Dict[str, Any]:
    """Fetch and extract readable text from a URL.

    Returns {"url": ..., "title": ..., "content": ..., "truncated": bool}.
    Routes through the WebSearchSkill page extractor (Readability-based)
    so we get article body, not raw HTML.
    """
    if not url or not isinstance(url, str):
        return {"error": "web_fetch: missing url"}
    if not url.startswith(("http://", "https://")):
        return {"error": "web_fetch: url must start with http:// or https://"}
    cap = max(500, min(int(max_chars or MAX_WEB_FETCH_CHARS), MAX_WEB_FETCH_CHARS))
    try:
        from src.skills.web_search_skill import get_web_search_skill
        skill = get_web_search_skill()
        page = skill.extract_page(url)
    except Exception as exc:
        return {"error": f"web_fetch failed: {type(exc).__name__}: {exc}"}
    if not page:
        return {"error": f"web_fetch: could not extract content from {url}"}
    content = str(page.get("content", "") or page.get("excerpt", ""))
    truncated = len(content) > cap
    return {
        "url": url,
        "title": str(page.get("title", ""))[:200],
        "content": content[:cap],
        "truncated": truncated,
    }


# ── Browser tools — read-only via the Foci Browser Eyes extension ────────
# Phase 7: gives the L1 inline access to a live browser via the chrome-
# extension + native messaging host (chrome-extension/native-host/
# foci_browser_host.py + src/skills/browser_skill.py). Read-only set
# only — interactive actions (navigate/click/type/scroll/eval_js) are
# Phase 7b under proactivity gating, mirroring Phase 1b's write-tool
# split. Returns {"error": ...} on connection/skill failures so the
# planner gets a structured signal rather than an exception.

# Cap on text extracted from a page in a single call. Pages routinely
# exceed 100K chars; the L1 doesn't need that much for any single turn.
MAX_BROWSER_TEXT_CHARS = 6_000


def _browser_skill():
    """Lazy import — keeps loki_tools loadable on systems where the
    browser native host isn't installed (most CI environments)."""
    from src.skills.browser_skill import get_browser_skill
    return get_browser_skill()


def _browser_call(action_name: str, fn) -> Dict[str, Any]:
    """Run a BrowserSkill call with uniform error handling.

    `fn` is a 0-arg callable returning the skill's raw response dict.
    Wraps connection errors / skill-level failures into a flat
    {"error": ...} so callers see a consistent shape.
    """
    try:
        result = fn()
    except Exception as exc:
        return {"error": f"{action_name} failed: {type(exc).__name__}: {exc}"}
    if isinstance(result, dict) and result.get("ok") is False:
        return {"error": f"{action_name}: {result.get('error', 'unknown')}"}
    return result if isinstance(result, dict) else {"result": result}


def browser_screenshot(tab_id: Optional[int] = None) -> Dict[str, Any]:
    """Capture the visible area of the active (or specified) tab.

    Returns {"image_data_url": "data:image/png;base64,..."} on success.
    The data URL can be large (~500KB+); callers should not log it
    verbatim. Suitable for direct rendering in a chat surface.
    """
    return _browser_call(
        "browser_screenshot",
        lambda: _browser_skill().screenshot(tab_id=tab_id),
    )


def browser_extract_text(selector: Optional[str] = None,
                         tab_id: Optional[int] = None,
                         max_chars: int = MAX_BROWSER_TEXT_CHARS
                         ) -> Dict[str, Any]:
    """Extract visible text from the active (or specified) tab, optionally
    scoped to a CSS selector. Truncated at MAX_BROWSER_TEXT_CHARS so a
    single page extract can't blow out the L1 prompt budget.
    """
    cap = max(500, min(int(max_chars or MAX_BROWSER_TEXT_CHARS),
                        MAX_BROWSER_TEXT_CHARS))
    raw = _browser_call(
        "browser_extract_text",
        lambda: _browser_skill().extract_text(
            selector=selector, tab_id=tab_id),
    )
    if "error" in raw:
        return raw
    text = str(raw.get("text") or raw.get("content") or "")
    truncated = len(text) > cap
    return {
        "text": text[:cap],
        "selector": selector,
        "truncated": truncated,
        "total_chars": len(text),
    }


def browser_get_page_info(tab_id: Optional[int] = None) -> Dict[str, Any]:
    """Return basic info about the active (or specified) tab — url,
    title, viewport size. Cheap; safe to call repeatedly to confirm
    state between other browser operations."""
    return _browser_call(
        "browser_get_page_info",
        lambda: _browser_skill().get_page_info(tab_id=tab_id),
    )


def browser_list_tabs() -> Dict[str, Any]:
    """List open tabs in the connected browser. Useful for picking a
    tab_id to target with subsequent calls."""
    return _browser_call(
        "browser_list_tabs",
        lambda: _browser_skill().list_tabs(),
    )


def browser_find_elements(query: str,
                          tab_id: Optional[int] = None) -> Dict[str, Any]:
    """Find page elements by natural-language description (e.g.
    'search bar', 'submit button'). Returns refs the planner can use
    in subsequent (Phase 7b) interactive calls."""
    if not query or not str(query).strip():
        return {"error": "browser_find_elements: empty query"}
    return _browser_call(
        "browser_find_elements",
        lambda: _browser_skill().find_elements(
            query=str(query).strip(), tab_id=tab_id),
    )


def browser_extract_html(selector: Optional[str] = None,
                         tab_id: Optional[int] = None,
                         max_chars: int = MAX_BROWSER_TEXT_CHARS
                         ) -> Dict[str, Any]:
    """Extract raw HTML from the active (or specified) tab, optionally
    scoped to a CSS selector. Capped at MAX_BROWSER_TEXT_CHARS to keep
    the L1 prompt budget bounded — pages routinely have 1MB+ of HTML.
    Read-only; no proactivity gating.
    """
    cap = max(500, min(int(max_chars or MAX_BROWSER_TEXT_CHARS),
                        MAX_BROWSER_TEXT_CHARS))
    raw = _browser_call(
        "browser_extract_html",
        lambda: _browser_skill().extract_html(
            selector=selector, tab_id=tab_id),
    )
    if "error" in raw:
        return raw
    html = str(raw.get("html") or raw.get("content") or "")
    truncated = len(html) > cap
    return {
        "html": html[:cap],
        "selector": selector,
        "truncated": truncated,
        "total_chars": len(html),
    }


# ── Interactive browser tools — validate-only, runtime applies on gate ────
# Phase 7b. Same shape as the file write tools (patch_file/write_file):
# the validate function below returns {"status": "validated",
# "preview": ...} WITHOUT touching the browser. The runtime decides
# whether to apply based on proactivity — same gating ladder as writes:
#   p0  — rejected
#   p1  — preview shown, stored as pending_browser_action, applied on
#         next affirmation
#   p2+ — applied immediately, audit signal emitted
#
# eval_js is intentionally NOT in this set. Arbitrary-JS execution
# against the user's authenticated browser is too sensitive for either
# p1 (most users can't audit JS at confirmation time) or p2+ (no time
# to audit at all). If a future PR adds it, gate it harder than this
# pattern — separate flag, explicit consent per-call.


def _browser_navigate_validate(url: str,
                               tab_id: Optional[int] = None,
                               description: str = "") -> Dict[str, Any]:
    """Validate a navigation request. Does NOT navigate."""
    if not url or not isinstance(url, str):
        return {"error": "browser_navigate: missing url"}
    if not url.startswith(("http://", "https://")):
        return {"error": "browser_navigate: url must start with http:// or https://"}
    preview = f"Navigate to {url}"
    if tab_id is not None:
        preview += f" (tab {tab_id})"
    return {
        "status": "validated",
        "preview": preview,
        "url": url,
    }


def _browser_click_validate(selector: str,
                            tab_id: Optional[int] = None,
                            description: str = "") -> Dict[str, Any]:
    """Validate a click. Does NOT click."""
    if not selector or not str(selector).strip():
        return {"error": "browser_click: missing selector"}
    sel = str(selector).strip()
    preview = f"Click element {sel!r}"
    if tab_id is not None:
        preview += f" (tab {tab_id})"
    return {"status": "validated", "preview": preview, "selector": sel}


def _browser_type_text_validate(selector: str, text: str,
                                tab_id: Optional[int] = None,
                                description: str = "") -> Dict[str, Any]:
    """Validate a type-text request. Does NOT type."""
    if not selector or not str(selector).strip():
        return {"error": "browser_type_text: missing selector"}
    if text is None:
        return {"error": "browser_type_text: missing text"}
    sel = str(selector).strip()
    text_str = str(text)
    # Show first 60 chars of the text in the preview so the user can
    # confirm what's about to be entered. Truncate aggressively — long
    # paste contents make the confirmation hard to read.
    text_preview = text_str if len(text_str) <= 60 else text_str[:57] + "..."
    preview = f"Type {text_preview!r} into {sel!r}"
    if tab_id is not None:
        preview += f" (tab {tab_id})"
    return {
        "status": "validated", "preview": preview,
        "selector": sel, "text": text_str,
    }


def _browser_scroll_validate(direction: str = "down", amount: int = 500,
                             tab_id: Optional[int] = None,
                             description: str = "") -> Dict[str, Any]:
    """Validate a scroll. Does NOT scroll."""
    direction = str(direction or "down").lower().strip()
    if direction not in ("up", "down", "left", "right"):
        return {"error": f"browser_scroll: invalid direction {direction!r}"}
    try:
        px = int(amount or 500)
    except (TypeError, ValueError):
        return {"error": f"browser_scroll: invalid amount {amount!r}"}
    px = max(50, min(px, 5000))
    preview = f"Scroll {direction} {px}px"
    if tab_id is not None:
        preview += f" (tab {tab_id})"
    return {
        "status": "validated", "preview": preview,
        "direction": direction, "amount": px,
    }


def _apply_browser_navigate(url: str,
                            tab_id: Optional[int] = None) -> Dict[str, Any]:
    return _browser_call(
        "browser_navigate",
        lambda: _browser_skill().navigate(url=url, tab_id=tab_id),
    )


def _apply_browser_click(selector: str,
                         tab_id: Optional[int] = None) -> Dict[str, Any]:
    return _browser_call(
        "browser_click",
        lambda: _browser_skill().click(selector=selector, tab_id=tab_id),
    )


def _apply_browser_type_text(selector: str, text: str,
                             tab_id: Optional[int] = None) -> Dict[str, Any]:
    return _browser_call(
        "browser_type_text",
        lambda: _browser_skill().type_text(
            selector=selector, text=text, tab_id=tab_id),
    )


def _apply_browser_scroll(direction: str = "down", amount: int = 500,
                          tab_id: Optional[int] = None) -> Dict[str, Any]:
    return _browser_call(
        "browser_scroll",
        lambda: _browser_skill().scroll(
            direction=direction, amount=amount, tab_id=tab_id),
    )


def apply_browser_action(tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a previously validated browser interactive call.

    Mirrors apply_write_tool: keeps the application logic in loki_tools
    so runtime_wrapper stays policy-only.
    """
    if tool == "browser_navigate":
        return _apply_browser_navigate(args.get("url", ""), args.get("tab_id"))
    if tool == "browser_click":
        return _apply_browser_click(
            args.get("selector", ""), args.get("tab_id"))
    if tool == "browser_type_text":
        return _apply_browser_type_text(
            args.get("selector", ""), args.get("text", ""),
            args.get("tab_id"))
    if tool == "browser_scroll":
        return _apply_browser_scroll(
            args.get("direction", "down"),
            args.get("amount", 500),
            args.get("tab_id"))
    return {"error": f"unknown browser interactive tool '{tool}'"}


# ── Write tools — validate-only inside the lookup loop ────────────────────

def patch_file(path: str, old_str: str, new_str: str,
               description: str = "") -> Dict[str, Any]:
    """Validate a targeted string replacement.

    Returns {"status": "validated", "path": ..., "diff": ...} on success.
    The runtime decides whether to apply based on proactivity; this
    function never modifies any file.

    old_str must appear exactly once — uniqueness is the contract that
    lets downstream consumers apply the patch without ambiguity.
    """
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if _is_sensitive(target):
        return {"error": f"path '{path}' is a sensitive file and cannot be written"}
    if not target.exists():
        return {"error": f"path '{path}' does not exist"}
    if not target.is_file():
        return {"error": f"path '{path}' is not a file"}
    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {"error": f"path '{path}' appears to be a binary file"}
    count = content.count(old_str)
    if count == 0:
        return {"error": f"old_str not found in '{path}' — copy it verbatim from a read_file result"}
    if count > 1:
        return {"error": f"old_str appears {count} times in '{path}'; must be unique — expand the context"}
    rel = str(target.relative_to(_project_root()))
    new_content = content.replace(old_str, new_str, 1)
    diff = _compute_diff(rel, content, new_content)
    return {"status": "validated", "path": rel, "diff": diff}


def write_file(path: str, content: str,
               description: str = "") -> Dict[str, Any]:
    """Validate a full-file create or overwrite.

    Returns {"status": "validated", "path": ..., "diff": ...} on success.
    For new files the diff is a preview of the first MAX_NEW_FILE_PREVIEW_LINES
    lines. Never modifies any file.
    """
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if _is_sensitive(target):
        return {"error": f"path '{path}' is a sensitive file and cannot be written"}
    if len(content.encode("utf-8", errors="replace")) > MAX_WRITE_BYTES:
        return {"error": f"content exceeds {MAX_WRITE_BYTES // 1000} KB limit"}
    rel = str(target.relative_to(_project_root())) if target.exists() else path
    if target.exists():
        if not target.is_file():
            return {"error": f"path '{path}' exists but is not a file"}
        try:
            old_content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return {"error": f"existing file '{path}' appears to be binary"}
        diff = _compute_diff(rel, old_content, content)
    else:
        preview = "\n".join(content.splitlines()[:MAX_NEW_FILE_PREVIEW_LINES])
        total = len(content.splitlines())
        suffix = f"\n... ({total - MAX_NEW_FILE_PREVIEW_LINES} more lines)" \
            if total > MAX_NEW_FILE_PREVIEW_LINES else ""
        diff = f"--- /dev/null\n+++ b/{rel}\n(new file, {total} lines)\n{preview}{suffix}"
    return {"status": "validated", "path": rel, "diff": diff}


def _apply_patch(path: str, old_str: str, new_str: str) -> Dict[str, Any]:
    """Apply a previously validated patch_file. Re-validates uniqueness."""
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    try:
        content = target.read_text(encoding="utf-8")
    except Exception as exc:
        return {"error": f"read failed before apply: {exc}"}
    count = content.count(old_str)
    if count != 1:
        return {"error": f"old_str now appears {count} times (content changed since validation)"}
    target.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
    return {"status": "applied", "path": str(target.relative_to(_project_root()))}


def _apply_write_file(path: str, content: str) -> Dict[str, Any]:
    """Apply a previously validated write_file."""
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.write_text(content, encoding="utf-8")
    except Exception as exc:
        return {"error": f"write failed: {exc}"}
    return {"status": "applied", "path": str(target.relative_to(_project_root()))}


def apply_write_tool(tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a previously validated write spec (tool + args).

    Called by the runtime after proactivity gating is satisfied.
    Keeps application logic here so loki_tools owns the full write
    surface and runtime_wrapper stays policy-only.
    """
    if tool == "patch_file":
        return _apply_patch(
            args.get("path", ""),
            args.get("old_str", ""),
            args.get("new_str", ""),
        )
    if tool == "write_file":
        return _apply_write_file(args.get("path", ""), args.get("content", ""))
    return {"error": f"unknown write tool '{tool}'"}


# Tool registries — name → callable.
# _TOOLS: read-only, execute synchronously in the lookup loop.
# _WRITE_TOOLS: validate-only in the lookup loop; apply via apply_write_tool().
_TOOLS = {
    "read_file": read_file,
    "grep": grep,
    "glob": glob,
    "list_dir": list_dir,
    "web_search": web_search,
    "web_fetch": web_fetch,
    "browser_screenshot": browser_screenshot,
    "browser_extract_text": browser_extract_text,
    "browser_extract_html": browser_extract_html,
    "browser_get_page_info": browser_get_page_info,
    "browser_list_tabs": browser_list_tabs,
    "browser_find_elements": browser_find_elements,
}
_WRITE_TOOLS = {
    "patch_file": patch_file,
    "write_file": write_file,
}
_BROWSER_INTERACTIVE_TOOLS = {
    "browser_navigate": _browser_navigate_validate,
    "browser_click": _browser_click_validate,
    "browser_type_text": _browser_type_text_validate,
    "browser_scroll": _browser_scroll_validate,
}


def execute(tool: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatch a single lookup or validation.

    Read tools execute immediately. Write tools validate (compute diff,
    check constraints) without applying — the runtime applies based on
    proactivity. Browser interactive tools follow the same validate-then-
    apply pattern via apply_browser_action(). Returns {"error": ...} on
    bad input.
    """
    if tool in _WRITE_TOOLS:
        registry = _WRITE_TOOLS
    elif tool in _BROWSER_INTERACTIVE_TOOLS:
        registry = _BROWSER_INTERACTIVE_TOOLS
    else:
        registry = _TOOLS
    fn = registry.get(tool)
    if fn is None:
        return {"error": f"unknown tool '{tool}'"}
    args = args or {}
    if not isinstance(args, dict):
        return {"error": f"args must be an object, got {type(args).__name__}"}
    try:
        return fn(**args)
    except TypeError as exc:
        return {"error": f"bad args for {tool}: {exc}"}


def is_write_tool(tool: str) -> bool:
    return tool in _WRITE_TOOLS


def is_browser_interactive(tool: str) -> bool:
    """True if `tool` mutates browser state and needs proactivity gating.
    Phase 7b: navigate / click / type_text / scroll — distinct from the
    read-only browser_* lookups in _TOOLS.
    """
    return tool in _BROWSER_INTERACTIVE_TOOLS


def available_tools() -> List[str]:
    return (
        list(_TOOLS.keys())
        + list(_WRITE_TOOLS.keys())
        + list(_BROWSER_INTERACTIVE_TOOLS.keys())
    )


def describe_lookup(lookup: Dict[str, Any]) -> str:
    """One-liner summary of a planned lookup, for UI surfacing.

    Used by the runtime to render a "🔎 Looking at: ..." progress message
    before lookups execute, so the user sees what Loki is doing.
    """
    tool = lookup.get("tool", "?")
    args = lookup.get("args") or {}
    if tool == "read_file":
        return f"read_file({args.get('path', '?')})"
    if tool == "grep":
        pattern = args.get("pattern", "?")
        path = args.get("path", ".")
        return f"grep({pattern!r} in {path})"
    if tool == "glob":
        return f"glob({args.get('pattern', '?')!r})"
    if tool == "list_dir":
        return f"list_dir({args.get('path', '.')})"
    if tool == "patch_file":
        return f"patch_file({args.get('path', '?')})"
    if tool == "write_file":
        return f"write_file({args.get('path', '?')})"
    if tool == "web_search":
        q = args.get("query", "?")
        return f"web_search({q!r})"
    if tool == "web_fetch":
        return f"web_fetch({args.get('url', '?')})"
    if tool == "browser_screenshot":
        return f"browser_screenshot(tab={args.get('tab_id', 'active')})"
    if tool == "browser_extract_text":
        sel = args.get("selector") or "<body>"
        return f"browser_extract_text({sel})"
    if tool == "browser_extract_html":
        sel = args.get("selector") or "<body>"
        return f"browser_extract_html({sel})"
    if tool == "browser_get_page_info":
        return "browser_get_page_info()"
    if tool == "browser_list_tabs":
        return "browser_list_tabs()"
    if tool == "browser_find_elements":
        return f"browser_find_elements({args.get('query', '?')!r})"
    if tool == "browser_navigate":
        return f"browser_navigate({args.get('url', '?')})"
    if tool == "browser_click":
        return f"browser_click({args.get('selector', '?')!r})"
    if tool == "browser_type_text":
        sel = args.get("selector", "?")
        text_preview = str(args.get("text", ""))[:40]
        return f"browser_type_text({sel!r}, {text_preview!r})"
    if tool == "browser_scroll":
        return f"browser_scroll({args.get('direction', 'down')}, {args.get('amount', 500)}px)"
    return f"{tool}({args})"


def summarize_result(lookup: Dict[str, Any], result: Dict[str, Any]) -> str:
    """One-liner summary of a tool's RESULT, for streaming-UX events.

    Phase 4: emitted after each lookup completes so the user sees
    real-time progress during multi-round explorations instead of
    waiting for the next round-start announcement or the final reply.

    Distinct from describe_lookup() which summarises the planned call;
    this summarises the outcome (line counts, match counts, errors).
    """
    if not isinstance(result, dict):
        return f"⚠️ {describe_lookup(lookup)} returned non-dict result"
    if "error" in result:
        return f"⚠️ {describe_lookup(lookup)}: {str(result['error'])[:120]}"
    tool = lookup.get("tool", "?")
    args = lookup.get("args") or {}
    if tool == "read_file":
        path = result.get("path", args.get("path", "?"))
        total = result.get("total_lines", 0)
        returned = len(result.get("lines", []) or [])
        suffix = " (truncated)" if result.get("truncated") else ""
        return f"📄 {path}: {returned}/{total} lines{suffix}"
    if tool == "grep":
        matches = result.get("matches", []) or []
        suffix = " (capped)" if result.get("truncated") else ""
        return f"🔍 grep: {len(matches)} matches{suffix}"
    if tool == "glob":
        paths = result.get("paths", []) or []
        suffix = " (capped)" if result.get("truncated") else ""
        return f"📋 glob: {len(paths)} paths{suffix}"
    if tool == "list_dir":
        entries = result.get("entries", []) or []
        path = result.get("path", args.get("path", "."))
        return f"📂 {path}: {len(entries)} entries"
    if tool == "patch_file" and result.get("status") == "validated":
        path = result.get("path", args.get("path", "?"))
        diff = result.get("diff", "")
        # Count changed lines for a fingerprint (additions + deletions).
        changed = sum(
            1 for ln in diff.splitlines()
            if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
        )
        return f"✏️ proposed patch to {path}: {changed} line change(s)"
    if tool == "write_file" and result.get("status") == "validated":
        path = result.get("path", args.get("path", "?"))
        return f"📝 proposed write to {path}"
    if tool == "web_search":
        results = result.get("results", []) or []
        return f"🌐 web_search: {len(results)} result(s)"
    if tool == "web_fetch":
        title = result.get("title", "") or result.get("url", "?")
        chars = len(result.get("content", "") or "")
        suffix = " (truncated)" if result.get("truncated") else ""
        return f"🌐 fetched {title[:60]}: {chars} chars{suffix}"
    if tool == "browser_screenshot":
        # The base64 data URL is huge; just confirm capture succeeded.
        if result.get("image_data_url") or result.get("imageDataUrl"):
            return "📸 browser screenshot captured"
        return "📸 browser screenshot: no data"
    if tool == "browser_extract_text":
        chars = result.get("total_chars", len(result.get("text", "") or ""))
        suffix = " (truncated)" if result.get("truncated") else ""
        return f"🌐 page text: {chars} chars{suffix}"
    if tool == "browser_get_page_info":
        url = result.get("url", "?")
        title = result.get("title", "")
        return f"🌐 page: {title[:50] or url}"
    if tool == "browser_list_tabs":
        tabs = result.get("tabs", []) or []
        return f"🪟 {len(tabs)} open tab(s)"
    if tool == "browser_find_elements":
        elements = result.get("elements", []) or result.get("results", []) or []
        return f"🎯 found {len(elements)} element(s)"
    if tool == "browser_extract_html":
        chars = result.get("total_chars", len(result.get("html", "") or ""))
        suffix = " (truncated)" if result.get("truncated") else ""
        return f"🌐 page HTML: {chars} chars{suffix}"
    if tool in ("browser_navigate", "browser_click",
                "browser_type_text", "browser_scroll") \
            and result.get("status") == "validated":
        # Phase 7b: validated interactive call awaiting apply.
        return f"🖱️ proposed: {result.get('preview', describe_lookup(lookup))}"
    return f"{describe_lookup(lookup)}: ok"
