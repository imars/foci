"""EditingSkill — Claude Code-style read/grep/glob/edit primitives.

focus_016 inc.1 ships read/grep/glob. inc.2 adds edit_file.

Purpose: let CoderAgent make surgical multi-file edits instead of
regenerating whole files. The existing full-file and diff-splice paths
remain intact; this is a new tool surface, not a replacement.

All methods are careful to be bounded and safe:
  - `read_file` paginates with offset/limit, rejects binary content,
    returns `cat -n` style output the LLM can reference by line.
  - `grep` uses ripgrep when available (falls back to pure-Python
    regex) and caps output size.
  - `glob` uses pathlib globs, sorted newest-first (mtime desc) to
    match Claude Code's ergonomics.
  - `edit_file` enforces old_string uniqueness (or replace_all),
    rejects empty old_string (no accidental prepend-everywhere),
    is idempotent on exact re-application (no-op with diagnostic),
    and routes through the permission matrix as destructive_local.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Hard ceilings protect context from runaway reads.
DEFAULT_READ_LIMIT_LINES = 2000
MAX_READ_LIMIT_LINES = 10_000
MAX_LINE_CHARS = 2000  # truncation applied per-line
MAX_GREP_RESULT_BYTES = 100_000
MAX_GLOB_RESULTS = 500

# Binary-ish extensions we refuse to read as text (saves prompts from
# garbage + keeps the tool obviously safe for code-editing contexts).
_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".zip", ".tar",
    ".gz", ".bz2", ".xz", ".7z", ".rar", ".mp3", ".mp4", ".mov",
    ".avi", ".mkv", ".flac", ".ogg", ".webm", ".wasm", ".bin",
    ".so", ".dylib", ".dll", ".exe", ".pyc", ".pyo",
}


class EditError(Exception):
    """Raised when an edit cannot be applied safely."""


class EditMatchError(EditError):
    """old_string not found or not unique in the file."""


class EditingSkill:
    """Facade over Read / Edit / Grep / Glob primitives."""

    def __init__(self) -> None:
        # Per-turn Read-before-Edit tracking (P1: docs/design/per_concept_sub_projects.md §6.5).
        # When `_require_read_before_edit` is True, `edit_file` refuses
        # any path that hasn't been observed by `read_file` (or marked via
        # `mark_read`) during the current turn. `begin_turn` resets the set;
        # `end_turn` deactivates the gate. Callers that aren't running in
        # fix-turn mode leave the gate off and retain historical behaviour.
        self._turn_reads: set[str] = set()
        self._require_read_before_edit: bool = False

    # ------------------------------------------------------------------
    # Read-before-Edit turn tracking
    # ------------------------------------------------------------------

    def _normalise_path(self, path: str | os.PathLike) -> str:
        p = Path(path).expanduser()
        try:
            return str(p.resolve(strict=False))
        except Exception:
            return str(p)

    def begin_turn(self, require_read: bool = True) -> None:
        """Start a new turn; enable Read-before-Edit enforcement."""
        self._turn_reads = set()
        self._require_read_before_edit = bool(require_read)

    def end_turn(self) -> None:
        """End the current turn; clear reads and disable enforcement."""
        self._turn_reads = set()
        self._require_read_before_edit = False

    def mark_read(self, path: str | os.PathLike) -> None:
        """Record that `path` was read this turn (used when content was
        loaded through a non-skill codepath but the coder runtime wants
        to document the read for gate purposes)."""
        self._turn_reads.add(self._normalise_path(path))

    def has_read(self, path: str | os.PathLike) -> bool:
        return self._normalise_path(path) in self._turn_reads

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def read_file(
        self,
        path: str | os.PathLike,
        offset: int = 1,
        limit: Optional[int] = None,
    ) -> str:
        """Read a text file with bounded line count + `cat -n` formatting.

        Args:
            path:   absolute or relative file path.
            offset: 1-based line number to start at. Defaults to 1.
            limit:  max lines to return. Defaults to 2000; capped at
                    MAX_READ_LIMIT_LINES.

        Returns a string where each line is `<lineno>\t<text>`. Missing
        files return a clear diagnostic rather than raising so the LLM
        can react without tripping an exception path in the caller.
        """
        p = Path(path).expanduser()
        if not p.exists():
            return f"# read_file: path not found: {p}"
        if p.is_dir():
            return f"# read_file: {p} is a directory, not a file"
        if p.suffix.lower() in _BINARY_EXTS:
            return f"# read_file: refusing to read binary by extension: {p}"
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return f"# read_file: unable to read {p}: {exc}"

        # Record the read for Read-before-Edit enforcement.
        self.mark_read(p)

        limit = limit if limit is not None else DEFAULT_READ_LIMIT_LINES
        limit = max(1, min(int(limit), MAX_READ_LIMIT_LINES))
        offset = max(1, int(offset))

        lines = raw.splitlines()
        end = offset - 1 + limit
        selected = lines[offset - 1:end]
        out_lines = []
        for i, line in enumerate(selected, start=offset):
            if len(line) > MAX_LINE_CHARS:
                line = line[:MAX_LINE_CHARS] + f"…(truncated, {len(line)} chars)"
            out_lines.append(f"{i}\t{line}")
        return "\n".join(out_lines)

    # ------------------------------------------------------------------
    # Grep
    # ------------------------------------------------------------------

    def grep(
        self,
        pattern: str,
        path: str | os.PathLike = ".",
        glob: Optional[str] = None,
        output_mode: str = "files_with_matches",
        head_limit: Optional[int] = None,
    ) -> str:
        """Regex search across files.

        Tries `rg` (ripgrep) when on PATH; falls back to a pure-Python
        walker otherwise. Output is always truncated at
        MAX_GREP_RESULT_BYTES.

        output_mode:
            "files_with_matches" — one path per match (default)
            "content"            — `path:line:match` lines
            "count"              — `path:<count>` lines
        """
        if not pattern:
            return "# grep: empty pattern"
        if output_mode not in ("files_with_matches", "content", "count"):
            return f"# grep: unknown output_mode: {output_mode}"
        rg = shutil.which("rg")
        if rg:
            return self._grep_rg(rg, pattern, path, glob, output_mode,
                                  head_limit)
        return self._grep_py(pattern, path, glob, output_mode, head_limit)

    def _grep_rg(self, rg_bin, pattern, path, glob, output_mode,
                 head_limit):
        args = [rg_bin, "--no-heading"]
        if output_mode == "files_with_matches":
            args.append("--files-with-matches")
        elif output_mode == "count":
            args.append("--count")
        elif output_mode == "content":
            # `path:line:match` — same shape as the pure-Python path.
            args.append("-n")
        if glob:
            args.extend(["--glob", glob])
        args.extend([pattern, str(path)])
        try:
            proc = subprocess.run(args, capture_output=True,
                                   text=True, timeout=15)
        except Exception as exc:
            return f"# grep: rg failed: {exc}"
        out = proc.stdout or ""
        if head_limit:
            out = "\n".join(out.splitlines()[:int(head_limit)])
        if len(out) > MAX_GREP_RESULT_BYTES:
            out = out[:MAX_GREP_RESULT_BYTES] + "\n# (truncated)"
        return out.strip() or "# grep: no matches"

    def _grep_py(self, pattern, path, glob, output_mode, head_limit):
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"# grep: invalid regex: {exc}"
        root = Path(path)
        if root.is_file():
            candidates: List[Path] = [root]
        elif root.is_dir():
            if glob:
                candidates = list(root.rglob(glob))
            else:
                candidates = [p for p in root.rglob("*") if p.is_file()]
        else:
            return f"# grep: no such path: {root}"
        # Cap walk size so a huge tree doesn't stall.
        candidates = candidates[:MAX_GLOB_RESULTS]
        matches_files: list[str] = []
        matches_content: list[str] = []
        for p in candidates:
            if not p.is_file() or p.suffix.lower() in _BINARY_EXTS:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            lines = text.splitlines()
            hits = 0
            for ln, line in enumerate(lines, start=1):
                if rx.search(line):
                    hits += 1
                    if output_mode == "content":
                        matches_content.append(f"{p}:{ln}:{line[:200]}")
            if hits:
                if output_mode == "files_with_matches":
                    matches_files.append(str(p))
                elif output_mode == "count":
                    matches_files.append(f"{p}:{hits}")
        if output_mode == "content":
            lines = matches_content
        else:
            lines = matches_files
        if head_limit:
            lines = lines[:int(head_limit)]
        out = "\n".join(lines)
        if len(out) > MAX_GREP_RESULT_BYTES:
            out = out[:MAX_GREP_RESULT_BYTES] + "\n# (truncated)"
        return out or "# grep: no matches"

    # ------------------------------------------------------------------
    # Glob
    # ------------------------------------------------------------------

    def glob(
        self,
        pattern: str,
        path: str | os.PathLike = ".",
        head_limit: Optional[int] = None,
    ) -> str:
        """Find files matching a glob, sorted by mtime (newest first).

        Returns a newline-separated list of paths. Capped at
        MAX_GLOB_RESULTS or `head_limit` if smaller.
        """
        if not pattern:
            return "# glob: empty pattern"
        root = Path(path).expanduser()
        if not root.exists():
            return f"# glob: path does not exist: {root}"
        try:
            matches = [p for p in root.rglob(pattern) if p.is_file()]
        except Exception as exc:
            return f"# glob: invalid pattern: {exc}"
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        cap = min(MAX_GLOB_RESULTS,
                   int(head_limit) if head_limit else MAX_GLOB_RESULTS)
        return "\n".join(str(p) for p in matches[:cap]) or "# glob: no matches"


    # ------------------------------------------------------------------
    # Edit (focus_016 inc.2)
    # ------------------------------------------------------------------

    def edit_file(
        self,
        path: str | os.PathLike,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> dict:
        """Apply a surgical edit to a file.

        Contract:
          - `old_string` MUST be non-empty (prevents accidental
            prepend-everywhere).
          - `old_string` must appear EXACTLY once in the file unless
            `replace_all=True`; non-unique matches raise EditMatchError.
          - If `old_string` is absent but `new_string` already present
            at the expected position the edit is a no-op with a
            diagnostic (idempotency).
          - Routed through src.skills.permissions as
            ('editing_skill', 'edit_file') with destructive_local
            category. Flag-off path is byte-identical to a naive write.

        Returns a dict: {ok, path, bytes_before, bytes_after,
        occurrences_replaced, idempotent, reason?}.
        """
        if not isinstance(old_string, str) or old_string == "":
            raise EditError("old_string must be a non-empty string")
        if not isinstance(new_string, str):
            raise EditError("new_string must be a string")
        if old_string == new_string:
            raise EditError("old_string and new_string are identical — no-op requested")

        # Read-before-Edit gate (P1: docs/design/per_concept_sub_projects.md §6.5).
        # When the turn has activated enforcement, refuse any path that
        # hasn't been passed through read_file or mark_read first. The
        # coder runtime is expected to issue an explicit read so the
        # model's attention lands on the current state before mutating.
        if self._require_read_before_edit and not self.has_read(path):
            raise EditError(
                f"edit_file: Read-before-Edit gate — {path} has not "
                f"been read this turn. Call read_file first so the "
                f"edit is against the current on-disk content."
            )

        # Permission gate (destructive_local). Flag-off path is a fast
        # no-op inside enforce(); PermissionDenied bubbles up so the
        # caller can surface the refusal through its own error channel.
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("editing_skill", "edit_file",
                    proactivity=current_proactivity(),
                    category="destructive_local")
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {
                    "ok": False, "path": str(path),
                    "bytes_before": 0, "bytes_after": 0,
                    "occurrences_replaced": 0, "idempotent": False,
                    "reason": f"permission denied: {exc}",
                }
            raise

        p = Path(path).expanduser()
        if not p.exists():
            raise EditMatchError(f"edit_file: path not found: {p}")
        if p.is_dir():
            raise EditError(f"edit_file: {p} is a directory, not a file")
        try:
            before = p.read_text(encoding="utf-8")
        except Exception as exc:
            raise EditError(f"edit_file: unable to read {p}: {exc}") from exc
        bytes_before = len(before)

        # Idempotency guard. If old_string is absent AND new_string is
        # already in place, treat as a successful no-op rather than
        # raising — matches Claude Code's behaviour of not penalising
        # a double-apply.
        if old_string not in before:
            if new_string and new_string in before:
                return {
                    "ok": True, "path": str(p),
                    "bytes_before": bytes_before, "bytes_after": bytes_before,
                    "occurrences_replaced": 0, "idempotent": True,
                    "reason": "new_string already present; old_string not found",
                }
            raise EditMatchError(
                f"edit_file: old_string not found in {p}. "
                f"Tip: read the file first and paste the exact text "
                f"to replace (whitespace-sensitive)."
            )

        count = before.count(old_string)
        if count > 1 and not replace_all:
            raise EditMatchError(
                f"edit_file: old_string appears {count} times in {p}. "
                f"Narrow the match or set replace_all=True."
            )

        if replace_all:
            after = before.replace(old_string, new_string)
            replaced = count
        else:
            after = before.replace(old_string, new_string, 1)
            replaced = 1

        p.write_text(after, encoding="utf-8")
        return {
            "ok": True, "path": str(p),
            "bytes_before": bytes_before, "bytes_after": len(after),
            "occurrences_replaced": replaced, "idempotent": False,
        }


_skill_instance: Optional[EditingSkill] = None


def get_editing_skill() -> EditingSkill:
    global _skill_instance
    if _skill_instance is None:
        _skill_instance = EditingSkill()
    return _skill_instance
