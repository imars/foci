"""Loki planner-callable read-only tools.

Lets the Loki planner look at the project before deciding what to say or
dispatch — the equivalent of Claude Code's Read/Grep/Glob, scoped to the
project root and capped to keep latency sub-second.

These tools are READ-ONLY by design. Any write/exec must go through the
agent pipeline so it inherits proactivity gating and audit trails.
"""
from __future__ import annotations

import fnmatch
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


# Hard caps — the local L1 LLM can over-request, so the runtime enforces
# limits regardless of what arguments come back from the planner.
MAX_READ_LINES = 200
MAX_GREP_MATCHES = 50
MAX_GLOB_PATHS = 100
MAX_LIST_ENTRIES = 100
SUBPROCESS_TIMEOUT_S = 3.0


def _project_root() -> Path:
    return Path.cwd().resolve()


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


def read_file(path: str, max_lines: int = MAX_READ_LINES) -> Dict[str, Any]:
    """Read a text file.

    Always returns `total_lines` so the planner can answer line-count
    questions without re-reading; `lines` holds the first `max_lines`
    (capped at MAX_READ_LINES) and `truncated` flags whether content
    was elided.
    """
    target = _scope(path)
    if target is None:
        return {"error": f"path '{path}' is outside the project root"}
    if not target.exists():
        return {"error": f"path '{path}' does not exist"}
    if not target.is_file():
        return {"error": f"path '{path}' is not a file"}
    cap = min(max_lines, MAX_READ_LINES)
    try:
        lines: List[str] = []
        total = 0
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                total += 1
                if i < cap:
                    lines.append(line.rstrip("\n"))
        return {
            "path": str(target.relative_to(_project_root())),
            "lines": lines,
            "total_lines": total,
            "truncated": total > cap,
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


# Tool registry — name → (callable, accepted-args). The planner emits
# {"tool": name, "args": {...}}; the runtime calls execute() to dispatch.
_TOOLS = {
    "read_file": read_file,
    "grep": grep,
    "glob": glob,
    "list_dir": list_dir,
}


def execute(tool: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatch a single lookup. Returns {"error": ...} on bad input."""
    fn = _TOOLS.get(tool)
    if fn is None:
        return {"error": f"unknown tool '{tool}'"}
    args = args or {}
    if not isinstance(args, dict):
        return {"error": f"args must be an object, got {type(args).__name__}"}
    try:
        return fn(**args)
    except TypeError as exc:
        return {"error": f"bad args for {tool}: {exc}"}


def available_tools() -> List[str]:
    return list(_TOOLS.keys())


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
    return f"{tool}({args})"
