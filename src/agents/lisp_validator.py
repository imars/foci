# src/agents/lisp_validator.py
"""Minimum-viable validator for .lisp / .cl / .el output files.

Promoted 2026-04-21 as candidate P1 from miner pass 2
(`out/miner/reports/2026-04-21-01-09-next-steps.md`): 9/10 lisp sessions
ended success=True after the tester emitted "No validation rules for
.lisp files." The coder was free to produce garbage tokens or
HTML-in-.lisp because no rule fired.

This module closes the gap with the smallest set of checks that flip
those nine sessions to failures — a gate, not a linter. Intentionally
does not implement a full Common Lisp reader:

    * Structural: parens balance (strings, line comments, block
      comments, character literals are skipped).
    * Content:    no raw HTML tags in the body (observed failure mode).
    * Size:       non-empty, under configurable ceiling.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

LISP_EXTENSIONS = (".lisp", ".cl", ".el")

DEFAULT_MAX_BYTES = 1_000_000  # matches tester convention for other langs

_HTML_MARKERS = (
    "<!doctype",
    "<html",
    "</html",
    "<script",
    "</script",
    "<style",
    "</style",
    "<body",
    "</body",
    "<head",
    "</head",
)


def is_lisp_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in LISP_EXTENSIONS


def _paren_balance_error(content: str) -> Optional[str]:
    """Walk the source; return a human-readable error if parens don't
    balance. None if OK.

    Skips: line comments (``;``), block comments (``#| ... |#``, with
    nesting), strings (``"..."`` with backslash escape), and single-char
    literals (``#\\x``, ``#\\(``, ``#\\)``, ``#\\Space`` — we only need
    to skip the next char to avoid counting ``#\\(`` as an open paren).
    """
    depth = 0
    i = 0
    n = len(content)
    block_depth = 0
    in_string = False
    open_count = 0
    close_count = 0
    while i < n:
        c = content[i]
        if in_string:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
            continue
        if block_depth > 0:
            if c == "|" and i + 1 < n and content[i + 1] == "#":
                block_depth -= 1
                i += 2
                continue
            if c == "#" and i + 1 < n and content[i + 1] == "|":
                block_depth += 1
                i += 2
                continue
            i += 1
            continue
        if c == ";":
            # Line comment to EOL.
            nl = content.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        if c == "#" and i + 1 < n:
            nxt = content[i + 1]
            if nxt == "|":
                block_depth = 1
                i += 2
                continue
            if nxt == "\\":
                # Character literal. Skip ``#\`` plus the next run of
                # characters that form the literal (a single char or a
                # character name like ``Space`` / ``Newline``). We only
                # need to skip at least one char so ``#\(`` isn't
                # counted — skipping through the next whitespace is
                # sufficient and safe.
                j = i + 2
                if j < n:
                    j += 1  # at minimum the char itself
                    while j < n and content[j].isalpha():
                        j += 1
                i = j
                continue
        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "(":
            depth += 1
            open_count += 1
            i += 1
            continue
        if c == ")":
            depth -= 1
            close_count += 1
            if depth < 0:
                return (
                    f"Unbalanced parens: extra ')' at byte {i} "
                    f"(closes before any matching '(')."
                )
            i += 1
            continue
        i += 1
    if in_string:
        return "Unterminated string literal — missing closing '\"'."
    if block_depth > 0:
        return "Unterminated block comment — missing '|#'."
    if depth != 0:
        return (
            f"Unbalanced parens: {open_count} open vs {close_count} "
            f"close (depth={depth} at end of file)."
        )
    if open_count == 0:
        return "No top-level parenthesised form — Lisp source must contain at least one ( … )."
    return None


def _html_marker_in_body(content: str) -> Optional[str]:
    """Return the first HTML-like marker found in the body, or None.

    Reject raw HTML tags anywhere in the file: the observed failure
    mode is the coder writing an HTML page into a .lisp output. Matching
    inside strings is fine — a Lisp program that legitimately contains
    ``<html>`` inside a string literal is vanishingly rare, and a false
    positive here still correctly signals that the output is not
    idiomatic Lisp.
    """
    lowered = content.lower()
    for marker in _HTML_MARKERS:
        if marker in lowered:
            return marker
    return None


def validate_lisp(
    content: str, filename: str, max_bytes: int = DEFAULT_MAX_BYTES,
) -> List[str]:
    """Return a list of issue strings. Empty list means the file passes.

    Callers should only invoke this when ``is_lisp_filename(filename)``
    is true; it makes no extension check of its own.
    """
    issues: List[str] = []
    if not content or not content.strip():
        issues.append(
            f"{filename} is empty — Lisp source must contain at least "
            f"one top-level form."
        )
        return issues
    size = len(content.encode("utf-8"))
    if size > max_bytes:
        issues.append(
            f"{filename} is {size} bytes, exceeds ceiling {max_bytes}. "
            f"Output a single-file implementation, not bundled assets."
        )
    html_hit = _html_marker_in_body(content)
    if html_hit:
        issues.append(
            f"{filename} contains HTML marker '{html_hit}' — output "
            f"Common Lisp source, not HTML. Emit code starting with a "
            f"top-level form like (defun … )."
        )
    paren_err = _paren_balance_error(content)
    if paren_err:
        issues.append(paren_err)
    return issues
