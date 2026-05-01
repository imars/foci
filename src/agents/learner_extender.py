"""LearnerExtender — primitive proposer + applier (Iterations 1, 1.5, 2).

Consumes the primitive_gap entries from a gap report (see
scripts/mine_gaps.py) and asks an LLM to propose a new DSL primitive
for each, validating the proposal directly against training pairs.
Iteration 1.5 adds a retry-with-feedback loop; Iteration 2 can apply
a validated proposal to src/transformers/dsl.py and commit it on a
feature branch for PR review.

**What's included:**
  - Proposer: propose_primitive() with retry-with-feedback loop
  - Applier (Iteration 2): apply_proposal() inserts a validated op
    into src/transformers/dsl.py + registers in OPS dict. Opt-in
    only via CLI --apply; default behavior is propose-only.
  - Branch commit helper: commit_proposal_to_branch() creates a
    feature branch off current HEAD, writes the edited dsl.py,
    commits, and returns the SHA. Never pushes — PR review is
    human-gated.

**What's NOT included** (still pending per project_learner_extender.md):
  - Auto-generated Phase-0 detector in learner.py (the op is
    available via DSL/TEST-protocol path, but no auto-detector yet)
  - ./arc.py solve-iter end-to-end re-validation (we validate
    directly via training_match + held-out test — faster, equivalent
    signal for this use case)
  - Full Anthropic tool-use agent loop with Edit/Bash tools

**Safety model:**
  - LLM output is parsed as JSON, not executed as raw text
  - Code string is scanned for banned tokens (imports beyond numpy,
    dunder access, subprocess, os.system, etc.) before exec
  - exec runs in a namespace containing ONLY numpy + builtins
  - Code is compiled with a filename marker for better tracebacks
  - Execution wrapped in try/except — any failure is a data point,
    not a crash
  - NOTE: Python's exec is not a true sandbox. This is "defense in
    depth, not prison" — assume LLM output could be malicious and
    treat the review step as load-bearing. Don't wire this to
    auto-apply without human review.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# Allowlist of import targets the proposer is permitted to use. Anything
# else — including other scipy submodules — stays blocked.
#   - numpy / np: the bedrock; the namespace pre-binds `np` so most
#     proposals don't even need an import line.
#   - scipy.ndimage: connected-component / morphological / measurement
#     operations the LLM keeps reaching for (label, center_of_mass,
#     binary_dilation, etc.). The 2026-04-30 verification batch had a
#     viable mirror_components_axis proposal banned because it used
#     scipy.ndimage.label; widening the allowlist to *just* this
#     submodule unlocks that shape of primitive without exposing
#     scipy.io / scipy.linalg / etc. (which carry file-I/O and C-ext
#     surface respectively). scipy.ndimage is pure-array numerics.

class _ScipyStub:
    """Restricted scipy namespace exposing only ndimage.

    Pre-bound in the proposal exec namespace so primitives can call
    `scipy.ndimage.label(mask)` without an explicit import line.
    Anything outside scipy.ndimage (scipy.io, scipy.linalg, etc.)
    is unreachable through this stub. The regex banlist also blocks
    `import scipy.io` etc., so the only way to access another scipy
    submodule would be a regex bypass — treat it as defense in depth.
    """
    __slots__ = ("ndimage",)

    def __init__(self, ndimage_module: Any) -> None:
        self.ndimage = ndimage_module


def _build_proposal_namespace() -> Dict[str, Any]:
    """Construct the locked-down namespace for exec'ing proposal code.

    Pre-binds:
      - `np` and `numpy` → real numpy
      - `scipy` → _ScipyStub exposing only .ndimage
      - `__builtins__` → real builtins (loop, range, etc. all needed)

    Falls back gracefully if scipy isn't installed (returns the
    pre-scipy namespace shape; `import scipy.ndimage` in the proposal
    will then ModuleNotFoundError → exec_error, surfacing a clear
    signal rather than mysteriously matching the regex but failing
    at runtime).
    """
    import numpy as np
    ns: Dict[str, Any] = {
        "np": np,
        "numpy": np,
        "__builtins__": __builtins__,
    }
    try:
        from scipy import ndimage as _ndi
        ns["scipy"] = _ScipyStub(_ndi)
    except ImportError:
        pass
    return ns


# ---------------------------------------------------------------------------
# Proposal exec watchdog
# ---------------------------------------------------------------------------
#
# 2026-05-01 wedge postmortem: a scale-100 batch ran 92% CPU for 4+ hours
# stuck on a single puzzle. Most likely cause: an LLM-proposed primitive
# with a CPU-bound infinite loop (e.g. `while True:` with a buggy break
# condition for some grid shape). The safety scan blocks unsafe TOKENS
# (imports, exec, etc.) but cannot prevent infinite loops in proposal
# code itself. Without a timeout, _evaluate_code spins forever.
#
# Fix: SIGALRM watchdog around each fn() call. Default budget 10s per
# pair — a primitive on a 30×30 grid should run in ms; 10s is generous
# headroom for legit work without letting a runaway eat hours.
#
# Falls back to no-op on platforms without SIGALRM (Windows). On Unix
# the alarm only delivers to the main thread; the extender runs there
# in our deployment so this is fine. If we ever multiplex proposals
# across threads, swap to a multiprocessing.Process watchdog.

_PROPOSAL_PER_PAIR_TIMEOUT_S = 10

# Stagnation detection — skip the LLM call entirely when the persistence
# log shows the proposer has stalled at the same outcome for the last N
# attempts on this puzzle. The signature compared is
# (outcome_class, train_matches, train_total). When all N most recent
# records share that triple, the proposer has demonstrably hit its
# ceiling on this puzzle: another retry burns ~5 LLM calls × ~30s with
# zero expected progress. A new primitive landing or a different LLM
# being wired in naturally re-engages the heuristic because the next
# outcome's signature shifts. See PR #461 follow-up #4.
_DEFAULT_STAGNATION_THRESHOLD = 3
_STAGNATION_THRESHOLD_ENV = "FOCI_EXTENDER_STAGNATION_THRESHOLD"


class _ProposalTimeoutError(Exception):
    """Raised when a proposal's fn() exec exceeds its per-pair budget."""


import contextlib  # NOTE: kept inline so the rest of this module's
                    # imports stay alphabetic at the top of the file


@contextlib.contextmanager
def _proposal_exec_timeout(seconds: int):
    """Context manager that raises _ProposalTimeoutError if its body
    runs longer than `seconds`. Uses SIGALRM (Unix only); on platforms
    without SIGALRM (Windows), no-op pass-through.

    Caller must run on the main thread — Python only delivers SIGALRM
    to the main thread. _evaluate_code and _run_on_test do; the
    extender hook in arc_learner.py does too.
    """
    import signal
    sigalrm = getattr(signal, "SIGALRM", None)
    if sigalrm is None or seconds <= 0:
        # No watchdog available, or disabled. Run uninterrupted.
        yield
        return

    def _on_alarm(signum, frame):
        raise _ProposalTimeoutError(
            f"proposal exec exceeded {seconds}s budget")

    old_handler = signal.signal(sigalrm, _on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(sigalrm, old_handler)


# Imports are validated structurally via AST in _check_imports_ast;
# regex can't reliably distinguish `from scipy import ndimage` (allowed
# — it imports the same submodule as `import scipy.ndimage`) from
# `from scipy import io` (banned), or catch the multi-target
# `from scipy import ndimage, io` escape.
_ALLOWED_IMPORT_MODULES = {"numpy", "np", "scipy.ndimage"}
# For `from <pkg> import <names>`: when <pkg> is in this dict, only
# names listed here are allowed. <pkg>=None means everything from it
# is fair game (e.g. `from numpy import ndarray` — numpy itself is
# allowed, so any submember is too).
_ALLOWED_FROM_NAMES = {
    "numpy": None,
    "np": None,                       # near-impossible in practice
    "scipy.ndimage": None,            # `from scipy.ndimage import label`
    "scipy": {"ndimage"},             # `from scipy import ndimage` only
}

# Patterns we refuse to exec. Not exhaustive — a motivated prompt
# injection could evade these. Treat as speed-bump, not fortress.
_BANNED_CODE_PATTERNS = [
    re.compile(r"__\w+__"),          # dunder access
    re.compile(r"\bopen\s*\("),
    re.compile(r"\bexec\s*\("),
    re.compile(r"\beval\s*\("),
    re.compile(r"\bcompile\s*\("),
    re.compile(r"\bglobals\s*\("),
    re.compile(r"\blocals\s*\("),
    re.compile(r"\bgetattr\s*\("),
    re.compile(r"\bsetattr\s*\("),
    re.compile(r"\bsubprocess\b"),
    re.compile(r"\bos\.\w+"),
    re.compile(r"\bsys\.\w+"),
    re.compile(r"\bsocket\b"),
]


@dataclass
class PrimitiveProposal:
    """Result of one LLM proposal, fully serializable for the report.

    The top-level fields reflect the BEST attempt across the
    retry-with-feedback loop (ranked by solves_training, then
    train_matches, then status != exec_error). Every attempt is
    preserved in `attempts` for diagnostics.
    """
    puzzle_id: str
    name: str = ""
    rationale: str = ""
    params_for_puzzle: Dict[str, Any] = field(default_factory=dict)
    # Iteration 2.5: a small list of plausible param dicts for this op
    # family, used to generate a Phase-0 auto-detector that can catch
    # *other* puzzles in the same family. The first entry is typically
    # params_for_puzzle itself. Empty → detector is not auto-generated.
    search_space: List[Dict[str, Any]] = field(default_factory=list)
    code: str = ""
    # Outcome
    status: str = "pending"   # pending | parse_error | banned_code |
                               # exec_error | no_function | runtime_error
                               # | invalid_output | evaluated | llm_error
                               # | stagnated  (skipped — past N outcomes
                               # showed no convergence on this puzzle)
    error: str = ""
    train_matches: int = 0
    train_total: int = 0
    test_input_correct: Optional[bool] = None  # if we also ran on test
    elapsed_s: float = 0.0
    # Retry-with-feedback loop. attempts[0] is the first try; later
    # entries are retries fed back the previous output diffs.
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    n_attempts: int = 0

    @property
    def solves_training(self) -> bool:
        return (self.status == "evaluated"
                and self.train_total > 0
                and self.train_matches == self.train_total)

    def to_dict(self) -> dict:
        return asdict(self)


_PROMPT_TEMPLATE = """You are a DSL primitive proposer for an ARC-AGI solver.
Given ARC puzzle training pairs, your job is to propose a new Python
function that transforms each input grid into the exact expected output.

CONTRACT:
- Write `def _op_<name>(grid: np.ndarray, params: dict) -> np.ndarray`
- numpy and scipy.ndimage are available — use scipy.ndimage.label,
  .center_of_mass, .binary_dilation, .find_objects etc. for
  connected-component / morphological / measurement operations
  rather than reimplementing a flood-fill by hand.
- No other imports. No other scipy submodules (not scipy.io, not
  scipy.linalg). No file I/O, no subprocess, no os/sys.
- `np` and `scipy` are pre-bound in the namespace; you can use them
  directly (e.g. `scipy.ndimage.label(mask)`) without an import line,
  but explicit `import numpy as np` / `import scipy.ndimage` are
  also accepted.
- For these example pairs the output has the SAME SHAPE as the input.
- Return a numpy int64 array (use `.astype(np.int64)` if needed).
- The function must be pure: no side effects, no global state.

EXISTING DSL PRIMITIVES (for context — do not call these, just know
they exist so you don't duplicate them):
  flip_h, flip_v, rot90/180/270, transpose, anti_transpose
  gravity(direction)            — slide non-zero cells to an edge
  color_map(mapping)            — per-cell color swap
  crop_fixed/crop_bbox_*        — sub-rectangle extraction
  tile_map                      — per-sub-tile fill
  split_merge(axis, op, color)  — combine halves via OR/AND/XOR
  periodic_fill                 — complete a repeating pattern
  keep_largest_component        — pick one connected component
  seed_recolor                  — recolor components from singletons
  seed_ray_fill(rays, seeds, stop_at)  — emit rays from seed cells
  block_corner_ray              — diagonal ray from rectangular block
  shape_match_recolor           — recolor components by shape match

Your proposal should cover a transformation family the existing
primitives CANNOT express (or cannot express with a tractable search
over their params).

PUZZLE: {puzzle_id}

TRAINING PAIRS (what the primitive must reproduce exactly):
{training_pairs_text}

RULE DESCRIPTION (the iterative solver's best natural-language guess;
may be noisy or wrong, treat as a hint, not ground truth):
{rule_description}

MECHANICAL FEATURES:
- any_shape_change: {any_shape_change}
- avg_size_ratio: {avg_size_ratio}
- max_new_colors: {max_new_colors}

Respond with ONLY a single JSON object, no prose before or after, in
this exact shape:

{{
  "name": "snake_case_primitive_name",
  "rationale": "1-3 sentences on why this primitive captures the pattern",
  "code": "def _op_<name>(grid, params):\\n    import numpy as np  # already in scope, but safe to re-import\\n    ...full function body...",
  "params_for_puzzle": {{"<param_name>": <json_value>, ...}},
  "search_space": [
    {{"<param_name>": <value_A>, ...}},
    {{"<param_name>": <value_B>, ...}},
    ...
  ]
}}

FIELD MEANINGS:
- `code`: a single Python function definition as a string (with \\n
  for newlines).
- `params_for_puzzle`: the exact dict that makes the function match
  THIS puzzle's training pairs. Used for in-sandbox validation.
- `search_space`: a small list (2-20 items) of plausible `params`
  dicts that this primitive family could take across *different*
  puzzles. Include `params_for_puzzle` as one entry plus a handful
  of natural variations — different axes, directions, colors,
  depths, etc. The auto-generated Phase-0 detector will try each
  entry on future puzzles and short-circuit on a training-match.
  Keep it SHORT — every entry becomes an O(train_pairs) check, and
  detectors run on every wrong puzzle, so 20+ combinations slow
  the whole batch. If the op is truly parameterless, return
  `[{{}}]` (a single empty-dict entry).
"""


_RETRY_PROMPT_TEMPLATE = """Your previous proposal for puzzle {puzzle_id}
matched {matches}/{total} training pairs. Below are the results per
pair — use them to correct the function. For each MISSED pair the
"Diff" block lists the specific cells where your output disagreed
with the expected output — focus your fix on those cells, not on the
matched pairs.

PREVIOUS CODE:
```python
{previous_code}
```

PREVIOUS params_for_puzzle: {previous_params}

PER-PAIR RESULTS:
{per_pair_feedback}

{error_context}
Fix the function so ALL {total} pairs match. You may change the code,
the params, or both. Keep the same contract (numpy-only,
def _op_<name>(grid, params) -> np.ndarray, same-shape). Respond with
the same JSON shape as before:

{{
  "name": "...",
  "rationale": "what you changed and why",
  "code": "def _op_<name>(grid, params):\\n    ...",
  "params_for_puzzle": {{...}}
}}
"""


def _format_pair_diff(expected, got, max_diffs: int = 30) -> str:
    """List the cells where `got` disagrees with `expected`.

    Returns lines like `(r, c): 3 → 0` that the LLM can scan to see
    exactly where its output went wrong. Caps at `max_diffs` entries
    so a 30×30 grid with ~half-mismatch doesn't blow out the prompt.

    Special cases:
      - If shapes differ: returns a single shape-mismatch line.
      - If `got` is None or unparseable as a 2-D list: returns
        an explanatory line, never raises.
      - If no diffs (shouldn't happen for MISSED pairs but defensive):
        returns "(no cell-level diff — shapes equal but output marked
        miss; check exact-match logic)".
    """
    if got is None:
        return "  Diff: (no output — code crashed before producing one)"
    try:
        h_e, w_e = len(expected), len(expected[0]) if expected else 0
        h_g = len(got)
        w_g = len(got[0]) if got else 0
    except (TypeError, IndexError):
        return "  Diff: (output not a 2-D grid — cannot diff)"
    if (h_e, w_e) != (h_g, w_g):
        return (f"  Diff: shape mismatch — expected {h_e}×{w_e}, "
                f"got {h_g}×{w_g}")

    diffs: List[str] = []
    for r in range(h_e):
        for c in range(w_e):
            ev = expected[r][c]
            gv = got[r][c]
            if ev != gv:
                diffs.append(f"({r}, {c}): {ev} → {gv}")
                if len(diffs) >= max_diffs:
                    break
        if len(diffs) >= max_diffs:
            break

    if not diffs:
        return ("  Diff: (no cell-level diff — shapes equal but output "
                "marked miss; check exact-match logic)")
    # Count remaining over-cap separately for an accurate "and N more"
    total = sum(
        1 for r in range(h_e) for c in range(w_e)
        if expected[r][c] != got[r][c])
    suffix = ""
    if total > len(diffs):
        suffix = f"\n  Diff: ...and {total - len(diffs)} more cells differ"
    return "  Diff (cells where got != expected):\n    " + "\n    ".join(
        diffs) + suffix


def _format_per_pair_feedback(train_pairs: List[dict],
                                per_pair: List[dict]) -> str:
    """Build the per-pair feedback block for the retry prompt.

    For MISSED pairs we include both the full grids AND a cell-by-cell
    diff. The diff is the load-bearing signal — eyeballing two grids
    of similar shape is hard for an LLM, but `(r, c): expected → got`
    is unambiguous.
    """
    lines: List[str] = []
    for i, (pair, result) in enumerate(zip(train_pairs, per_pair)):
        tag = "MATCHED" if result.get("matched") else "MISSED"
        lines.append(f"Pair {i + 1} [{tag}]")
        lines.append(f"  Input:    {_format_grid(pair['input'])}")
        lines.append(f"  Expected: {_format_grid(pair['output'])}")
        if result.get("matched"):
            continue
        if result.get("error"):
            lines.append(f"  Error:    {result['error']}")
            continue
        got = result.get("output")
        if got is not None:
            lines.append(f"  Got:      {_format_grid(got)}")
        lines.append(_format_pair_diff(pair["output"], got))
    return "\n".join(lines)


def _format_grid(g) -> str:
    """Compact grid as rows. Keeps size small for the prompt."""
    rows = [repr(list(row)) for row in g]
    return "[\n  " + ",\n  ".join(rows) + "\n]"


def _format_training_pairs(train_pairs: List[dict], max_pairs: int = 4) -> str:
    out = []
    for i, pair in enumerate(train_pairs[:max_pairs]):
        out.append(f"Pair {i + 1}:\n"
                    f"Input:\n{_format_grid(pair['input'])}\n"
                    f"Output:\n{_format_grid(pair['output'])}")
    return "\n\n".join(out)


def _format_prior_attempts(records: List[Dict[str, Any]],
                            max_records: int = 3,
                            max_code_lines: int = 40) -> str:
    """Build a 'PRIOR ATTEMPTS' block from past extender outcomes for
    one puzzle. Returns '' when records is empty so cold-start
    callers see no behavioral change.

    For each record up to `max_records`:
      - One-line summary (name, matches/total, outcome_class, attempts)
      - For partial-match records, the full code (truncated to
        `max_code_lines`) so the LLM can iterate from the closest
        prior attempt rather than start cold.

    Records are shown most-recent first (we iterate the list as-is —
    the JSONL log is append-only, so newest is at the end; reverse
    to put it first).
    """
    if not records:
        return ""
    # Most recent first; cap to max_records.
    ordered = list(reversed(records))[:max_records]
    lines: List[str] = [
        "PRIOR ATTEMPTS ON THIS PUZZLE (most recent first):",
        "",
        "These are previous extender proposals that did NOT fully solve",
        "the training pairs. You can build on the best partial — or",
        "take a different angle entirely if the prior structure is wrong.",
        "",
    ]
    for i, rec in enumerate(ordered, 1):
        name = rec.get("name") or "(unnamed)"
        m = rec.get("train_matches", 0)
        t = rec.get("train_total", 0)
        cls = rec.get("outcome_class", "?")
        att = rec.get("n_attempts", 0)
        ts = rec.get("timestamp", "")
        lines.append(
            f"--- Attempt {i}: {name}  ({m}/{t}, {cls}, "
            f"{att} retries, {ts}) ---")
        if cls == "partial" and rec.get("code"):
            code_lines = (rec["code"] or "").split("\n")
            shown = code_lines[:max_code_lines]
            lines.append("Code (matched {0}/{1} pairs):".format(m, t))
            lines.extend(f"  {ln}" for ln in shown)
            if len(code_lines) > max_code_lines:
                lines.append(
                    f"  ...[truncated; {len(code_lines) - max_code_lines}"
                    f" more lines]")
        lines.append("")
    return "\n".join(lines)


def _strip_comments_and_strings(code: str) -> str:
    """Replace the body of every comment and string literal with spaces,
    preserving offsets so error messages stay sensible. Lets the safety
    regex run only against actual *code* tokens — words like "from" in
    a comment or `"open"` in a docstring don't trip the scan.

    On a tokenize failure (rare; the proposal already compiled in the
    extender's earlier exec step, so syntax errors are uncommon), fall
    back to the unsanitized source. The downstream regex then accepts
    the historical false-positive risk rather than letting a tokenize
    bug short-circuit the scan entirely.
    """
    import io
    import tokenize

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code

    # Token types whose .string content is non-code and should not be
    # exposed to the banned-pattern regex. STRING covers regular and
    # triple-quoted strings, including b"..." and r"...". COMMENT covers
    # # comments. FSTRING_* tokens (Python 3.12+) carry the literal
    # parts of f-strings; the {expr} parts come back as separate tokens
    # and are NOT skipped, so a real `f"{__import__('os')}"` still gets
    # scanned via its inner expression tokens.
    SKIP = {tokenize.COMMENT, tokenize.STRING}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        t = getattr(tokenize, name, None)
        if t is not None:
            SKIP.add(t)

    lines = code.split("\n")
    # Mutable per-line lists so we can blank out specific column ranges.
    line_chars = [list(line) for line in lines]
    for tok in tokens:
        if tok.type not in SKIP:
            continue
        (sr, sc), (er, ec) = tok.start, tok.end
        # tokenize uses 1-based row, 0-based col
        for row in range(sr - 1, er):
            if row < 0 or row >= len(line_chars):
                continue
            cols = line_chars[row]
            lo = sc if row == sr - 1 else 0
            hi = ec if row == er - 1 else len(cols)
            for c in range(lo, min(hi, len(cols))):
                cols[c] = " "
    return "\n".join("".join(cs) for cs in line_chars)


def _check_imports_ast(code: str) -> List[str]:
    """Validate every Import / ImportFrom statement against the allowlist.

    Walks the AST so we correctly handle multi-target forms like
    `from scipy import ndimage, io` (the io part bans the line) and
    distinguish `from scipy import ndimage` (allowed — same submodule
    as `import scipy.ndimage`) from `from scipy import io` (banned).

    On a parse failure (rare; the extender's exec path catches syntax
    errors as exec_error anyway), returns no violations — let exec
    surface the syntax issue rather than double-reporting.
    """
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORT_MODULES:
                    violations.append(
                        f"banned import: `import {alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            allowed_names = _ALLOWED_FROM_NAMES.get(mod)
            if mod not in _ALLOWED_FROM_NAMES:
                violations.append(
                    f"banned import: `from {mod} import ...`")
                continue
            if allowed_names is None:
                continue   # any name from this module is fine
            for alias in node.names:
                if alias.name not in allowed_names:
                    violations.append(
                        f"banned import: "
                        f"`from {mod} import {alias.name}`")
    return violations


def _code_safety_violations(code: str) -> List[str]:
    """Return a list of banned pattern descriptions found in the code.

    Two passes:
      1. Token-pattern regex against comment/string-stripped code (catches
         dunder access, exec/eval/open calls, os/sys references, etc.).
      2. AST-based import validation (catches non-allowlisted import
         targets, including multi-target `from scipy import ndimage, io`
         escapes that pure regex can't reliably flag).

    Strips comments and string literals before the regex pass so words
    like "from" in a comment or `"open"` in a docstring don't trip the
    scan (PR #450 fix). The AST pass operates on the original source so
    it can distinguish `from scipy import ndimage` (allowed) from
    `from scipy import io` (banned).
    """
    scrubbed = _strip_comments_and_strings(code)
    hits: List[str] = []
    for pat in _BANNED_CODE_PATTERNS:
        m = pat.search(scrubbed)
        if m:
            hits.append(f"{pat.pattern} (matched {m.group(0)!r})")
    hits.extend(_check_imports_ast(code))
    return hits


def _extract_json(text: str) -> Optional[dict]:
    """Pull the first {...} JSON object out of LLM text, tolerating
    prose around it."""
    # Fast path: whole thing is JSON
    text = text.strip()
    if text.startswith("```"):
        # Strip leading fence, possibly with 'json' language tag
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find the first balanced-ish JSON object in the text.
    start = text.find("{")
    while start != -1:
        # Try progressively longer substrings until one parses
        depth = 0
        for end in range(start, len(text)):
            c = text[end]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:end + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def _evaluate_code(code: str,
                    params: dict,
                    train_pairs: List[dict]) -> tuple:
    """Compile, exec, and run the proposed primitive on each train pair.

    Returns (status, error_msg, matches, total, fn_name, per_pair).
    `per_pair` is a list of dicts with keys {matched, output, error}
    aligned with train_pairs — used by the retry-with-feedback loop so
    the next prompt can show the LLM its actual wrong outputs.
    """
    import numpy as np

    # Static safety scan first
    violations = _code_safety_violations(code)
    if violations:
        return ("banned_code", "; ".join(violations), 0, 0, "", [])

    # Restricted namespace — numpy + scipy.ndimage stub + builtins.
    # See _build_proposal_namespace for the contract.
    namespace = _build_proposal_namespace()
    try:
        compiled = compile(code, "<proposed_primitive>", "exec")
        exec(compiled, namespace)
    except Exception as e:
        return ("exec_error", f"{type(e).__name__}: {e}", 0, 0, "", [])

    # Find the function — prefer one whose name starts with _op_
    fn = None
    fn_name = ""
    for k, v in namespace.items():
        if callable(v) and k.startswith("_op_"):
            fn = v
            fn_name = k
            break
    if fn is None:
        # Fall back: any callable defined by the code (ignore numpy/builtins)
        for k, v in namespace.items():
            if callable(v) and k not in {"np", "numpy"} \
                    and not k.startswith("_") and not k == "__builtins__":
                fn = v
                fn_name = k
                break
    if fn is None:
        return ("no_function", "no function defined in proposed code",
                0, 0, "", [])

    matches = 0
    total = len(train_pairs)
    per_pair: List[dict] = []
    for pair in train_pairs:
        try:
            inp = np.array(pair["input"], dtype=np.int64)
            expected = np.array(pair["output"], dtype=np.int64)
            with _proposal_exec_timeout(_PROPOSAL_PER_PAIR_TIMEOUT_S):
                out = fn(inp.copy(), dict(params))
            out_arr = np.asarray(out)
            matched = (out_arr.shape == expected.shape
                       and bool(np.array_equal(out_arr, expected)))
            if matched:
                matches += 1
            per_pair.append({
                "matched": matched,
                "output": out_arr.tolist() if hasattr(out_arr, "tolist")
                          else list(out_arr),
                "error": "",
            })
        except _ProposalTimeoutError as e:
            # The proposal looped (or took absurdly long) on this pair.
            # Treat as a miss with a clear signal — and do NOT retry
            # subsequent pairs against the same function: if it ran
            # away on pair N it'll likely run away on N+1 too. The
            # extender's outer retry loop gets to ask for new code
            # entirely.
            per_pair.append({
                "matched": False, "output": None,
                "error": f"_ProposalTimeoutError: {e}",
            })
            for _remaining in train_pairs[len(per_pair):]:
                per_pair.append({
                    "matched": False, "output": None,
                    "error": ("skipped after prior pair timed out — "
                              "function suspected of looping"),
                })
            break
        except Exception as e:
            # Any other exception counts as a miss; continue so we
            # get a full tally (useful when the function matches 2/3
            # — that's better signal than "crashes").
            per_pair.append({
                "matched": False,
                "output": None,
                "error": f"{type(e).__name__}: {e}",
            })

    return ("evaluated", "", matches, total, fn_name, per_pair)


def _run_on_test(code: str, params: dict,
                  test_input, test_expected) -> Optional[bool]:
    """Run the proposed code on the held-out test input if we have
    expected output. Returns True/False or None if evaluation failed."""
    import numpy as np
    namespace = _build_proposal_namespace()
    try:
        exec(compile(code, "<proposed_primitive>", "exec"), namespace)
    except Exception:
        return None
    fn = next((v for k, v in namespace.items()
               if callable(v) and k.startswith("_op_")), None)
    if fn is None:
        return None
    try:
        inp = np.array(test_input, dtype=np.int64)
        with _proposal_exec_timeout(_PROPOSAL_PER_PAIR_TIMEOUT_S):
            out = fn(inp.copy(), dict(params))
        exp = np.array(test_expected, dtype=np.int64)
        out_arr = np.asarray(out)
        return (out_arr.shape == exp.shape
                and bool(np.array_equal(out_arr, exp)))
    except (_ProposalTimeoutError, Exception):
        return False


def _resolve_stagnation_threshold(threshold: Optional[int]) -> int:
    """Resolve the effective stagnation threshold.

    Priority:
      1. Explicit `threshold` arg (caller override)
      2. `FOCI_EXTENDER_STAGNATION_THRESHOLD` env var (operator tunable)
      3. _DEFAULT_STAGNATION_THRESHOLD (3)

    Values <= 0 disable stagnation detection (the heuristic returns
    "not stagnated" for any record set), so future sessions can opt out
    without having to wire a new flag through every caller.
    """
    if threshold is not None:
        return threshold
    import os as _os
    raw = _os.environ.get(_STAGNATION_THRESHOLD_ENV)
    if raw is None:
        return _DEFAULT_STAGNATION_THRESHOLD
    try:
        return int(raw)
    except ValueError:
        return _DEFAULT_STAGNATION_THRESHOLD


def _detect_stagnation(
    records: List[Dict[str, Any]],
    *,
    threshold: int,
) -> Optional[Dict[str, Any]]:
    """Return a {'signature': ..., 'count': N} dict when the most recent
    `threshold` records all share the same
    `(outcome_class, train_matches, train_total)` triple. Otherwise None.

    Records are expected in append (chronological) order — the JSONL log
    appends to EOF, so `records[-N:]` are the newest N. If `records` has
    fewer than `threshold` entries, returns None (cold-start: let the
    proposer run normally).

    A "full"-class outcome in the most recent record is treated as NOT
    stagnated even if the triple matches across N records — the
    in-batch auto-apply path should have landed it, so the puzzle is
    presumed novel. This is defensive only; by construction a viable
    proposal flips the puzzle's status before we'd revisit it.

    Threshold <= 0 disables detection (always returns None).
    """
    if threshold <= 0 or len(records) < threshold:
        return None
    recent = records[-threshold:]
    signatures = [
        (r.get("outcome_class"), r.get("train_matches"), r.get("train_total"))
        for r in recent
    ]
    first = signatures[0]
    if any(sig != first for sig in signatures[1:]):
        return None
    if first[0] == "full":
        # Defensive: a full-match outcome means a prior batch should
        # have landed it. Re-run rather than skip.
        return None
    return {"signature": first, "count": threshold}


class LearnerExtender:
    """Proposes new DSL primitives for primitive_gap puzzles.

    Usage:
        extender = LearnerExtender(llm)
        result = extender.propose_primitive(puzzle_entry)
        report = extender.run_over_gap_report(path, limit=5)
    """

    def __init__(self, llm: Any, signal_bus: Any = None) -> None:
        """llm: any object with .invoke(prompt) -> AIMessage-like (has
        .content). FallbackLLM or any ChatModel works."""
        self.llm = llm
        self.signal_bus = signal_bus

    def _build_prompt(self, puzzle_entry: dict) -> str:
        mech = puzzle_entry.get("mechanical", {}) or {}
        base = _PROMPT_TEMPLATE.format(
            puzzle_id=puzzle_entry.get("puzzle_id", "?"),
            training_pairs_text=_format_training_pairs(
                puzzle_entry.get("train_pairs", [])),
            rule_description=puzzle_entry.get("rule_description",
                                                "(none)")[:300],
            any_shape_change=mech.get("any_shape_change", "?"),
            avg_size_ratio=mech.get("avg_size_ratio", "?"),
            max_new_colors=mech.get("max_new_colors", "?"),
        )
        # Warm-start: if the persistence log has prior attempts on this
        # puzzle, append a "PRIOR ATTEMPTS" block so the LLM iterates
        # against history instead of relitigating the same wrong
        # structure each batch (cross-batch trajectory of 4938f0c2
        # showed proposals stagnating at 1/3 with shifting names but
        # the same broken shape — see PR #454's verification table).
        pid = puzzle_entry.get("puzzle_id", "")
        if pid:
            try:
                prior = read_proposal_outcomes(puzzle_id=pid)
            except Exception:
                prior = []
            warm_block = _format_prior_attempts(prior)
            if warm_block:
                return base + "\n\n" + warm_block
        return base

    def propose_primitive(self,
                            puzzle_entry: dict,
                            max_retries: int = 4,
                            verbose: bool = False,
                            stagnation_threshold: Optional[int] = None,
                            ) -> PrimitiveProposal:
        """Prompt the LLM for one primitive proposal + validate it,
        with a retry-with-feedback loop.

        Each attempt's outcome is recorded in `proposal.attempts`.
        Retries fire when:
          - status is 'evaluated' and matches < total (partial), OR
          - status is 'exec_error' (code crashed, might be fixable), OR
          - status is 'parse_error' (JSON malformed — ask again)
        We do NOT retry on:
          - 'banned_code' (safety fail — asking again risks regression)
          - 'llm_error'   (upstream failure, retrying won't help)
          - 'no_function' (indicates deeper misunderstanding — rare)

        Returns the BEST attempt by (solves_training, train_matches,
        status != 'exec_error').

        Default budget is max_retries=4 (5 total attempts). The 2026-04-30
        verification batch had 2 puzzles whose proposals reached
        partial-match (1/N) and stagnated at the previous max_retries=2
        cap; widening the budget gives the LLM more chances to converge.

        Stagnation short-circuit: if the persistence log shows the past
        `stagnation_threshold` outcomes for this puzzle all share the
        same (outcome_class, matches, total) triple, returns a stub
        proposal with status='stagnated' WITHOUT calling the LLM. The
        threshold defaults to _DEFAULT_STAGNATION_THRESHOLD (3) and is
        overridable via the kwarg or the FOCI_EXTENDER_STAGNATION_THRESHOLD
        env var. Pass <= 0 to disable.
        """
        pid = puzzle_entry.get("puzzle_id", "?")
        train_pairs = puzzle_entry.get("train_pairs", [])
        t0 = time.time()

        # Stagnation short-circuit (PR #461 follow-up #4). Read the
        # persistence log for this puzzle and bail before any LLM call
        # if the proposer has demonstrably stalled. Wrap in try/except
        # — a corrupted log MUST NOT prevent a proposal attempt.
        threshold = _resolve_stagnation_threshold(stagnation_threshold)
        if pid and pid != "?" and threshold > 0:
            try:
                prior = read_proposal_outcomes(puzzle_id=pid)
            except Exception:
                prior = []
            stag = _detect_stagnation(prior, threshold=threshold)
            if stag is not None:
                cls, m, t = stag["signature"]
                stub = PrimitiveProposal(puzzle_id=pid)
                stub.status = "stagnated"
                stub.error = (
                    f"skipped LLM call: last {stag['count']} outcomes "
                    f"all converged to outcome_class={cls!r} "
                    f"matches={m}/{t}; proposer has stalled on this puzzle"
                )
                stub.train_matches = int(m or 0)
                stub.train_total = int(t or 0)
                stub.elapsed_s = round(time.time() - t0, 2)
                stub.n_attempts = 0
                return stub

        # Accumulate attempts. best_proposal is re-assigned each time
        # we find a strictly better result.
        attempts: List[Dict[str, Any]] = []
        best: Optional[PrimitiveProposal] = None

        prompt = self._build_prompt(puzzle_entry)
        prev_code: str = ""
        prev_params: dict = {}
        prev_per_pair: List[dict] = []
        prev_status: str = ""
        prev_error: str = ""

        for attempt_idx in range(max_retries + 1):
            if attempt_idx > 0:
                # Build retry prompt using the previous attempt's
                # actual outputs.
                error_context = ""
                if prev_status == "exec_error":
                    error_context = (f"NOTE: Your previous code crashed "
                                      f"at runtime: {prev_error}\n\n")
                elif prev_status == "parse_error":
                    error_context = ("NOTE: Your previous response was not "
                                      "valid JSON. Respond with ONLY a JSON "
                                      "object this time.\n\n")
                per_pair_feedback = (
                    _format_per_pair_feedback(train_pairs, prev_per_pair)
                    if prev_per_pair else "(no per-pair results — code "
                    "crashed before producing any)"
                )
                prompt = _RETRY_PROMPT_TEMPLATE.format(
                    puzzle_id=pid,
                    matches=sum(1 for r in prev_per_pair
                                 if r.get("matched")),
                    total=len(train_pairs),
                    previous_code=prev_code or "(none — parse failed)",
                    previous_params=json.dumps(prev_params),
                    per_pair_feedback=per_pair_feedback,
                    error_context=error_context,
                )

            proposal = self._one_attempt(
                pid, prompt, train_pairs, puzzle_entry.get("test_pair"))
            proposal.n_attempts = attempt_idx + 1
            attempt_record = {
                "idx": attempt_idx,
                "status": proposal.status,
                "name": proposal.name,
                "matches": proposal.train_matches,
                "total": proposal.train_total,
                "error": proposal.error[:300],
                "code_len": len(proposal.code),
            }
            attempts.append(attempt_record)
            if verbose:
                print(f"    attempt {attempt_idx + 1}: status={proposal.status} "
                      f"matches={proposal.train_matches}/"
                      f"{proposal.train_total}")

            # Update 'best'
            if best is None or _is_better(proposal, best):
                best = proposal

            # Early exit on full solve
            if proposal.solves_training:
                break

            # Should we retry?
            retriable = proposal.status in (
                "evaluated", "exec_error", "parse_error")
            if not retriable or attempt_idx == max_retries:
                break

            # Seed the retry prompt
            prev_code = proposal.code
            prev_params = proposal.params_for_puzzle
            prev_status = proposal.status
            prev_error = proposal.error
            # Re-run evaluation to capture per_pair (we threw it away
            # in _one_attempt) — cheap since the code is small.
            if proposal.status == "evaluated" and proposal.code:
                _, _, _, _, _, prev_per_pair = _evaluate_code(
                    proposal.code, proposal.params_for_puzzle, train_pairs)
            else:
                prev_per_pair = []

        assert best is not None
        best.attempts = attempts
        best.n_attempts = len(attempts)
        best.elapsed_s = round(time.time() - t0, 2)
        return best

    def _one_attempt(self,
                      pid: str,
                      prompt: str,
                      train_pairs: List[dict],
                      test_pair: Optional[dict]
                      ) -> PrimitiveProposal:
        """Single proposal → parse → evaluate. No retry logic here.

        Does NOT set attempts/n_attempts/elapsed_s — the outer loop
        manages those.
        """
        proposal = PrimitiveProposal(puzzle_id=pid)

        try:
            response = self.llm.invoke(prompt)
            text = (response.content if hasattr(response, "content")
                    else str(response))
        except Exception as e:
            proposal.status = "llm_error"
            proposal.error = f"{type(e).__name__}: {e}"
            return proposal

        parsed = _extract_json(text)
        if parsed is None:
            proposal.status = "parse_error"
            proposal.error = f"no JSON object in response (len={len(text)})"
            return proposal

        proposal.name = parsed.get("name", "")
        proposal.rationale = parsed.get("rationale", "")
        proposal.code = parsed.get("code", "")
        proposal.params_for_puzzle = parsed.get("params_for_puzzle", {}) or {}
        raw_search = parsed.get("search_space") or []
        # Only keep entries that are dicts with JSON-serializable values.
        # Silently drop malformed items — we don't want one bad entry
        # to crash the whole detector-apply step downstream.
        if isinstance(raw_search, list):
            proposal.search_space = [s for s in raw_search
                                       if isinstance(s, dict)]

        if not proposal.code:
            proposal.status = "parse_error"
            proposal.error = "proposal missing 'code' field"
            return proposal

        status, err, matches, total, _fn_name, _per_pair = _evaluate_code(
            proposal.code, proposal.params_for_puzzle, train_pairs)
        proposal.status = status
        proposal.error = err
        proposal.train_matches = matches
        proposal.train_total = total

        if proposal.solves_training and test_pair is not None:
            proposal.test_input_correct = _run_on_test(
                proposal.code, proposal.params_for_puzzle,
                test_pair.get("input"), test_pair.get("output"))

        return proposal

    def run_over_gap_report(self,
                             gap_report_path: str,
                             limit: Optional[int] = None,
                             max_retries: int = 4,
                             verbose: bool = True
                             ) -> Dict[str, Any]:
        """Propose primitives for every primitive_gap entry in the
        gap report. Returns a structured summary."""
        report = json.loads(Path(gap_report_path).read_text())
        puzzles = report.get("puzzles", {})
        gaps = [(pid, entry) for pid, entry in puzzles.items()
                if entry.get("category") == "primitive_gap"]
        if limit:
            gaps = gaps[:limit]

        results: List[PrimitiveProposal] = []
        for i, (pid, entry) in enumerate(gaps, 1):
            entry = dict(entry)
            entry["puzzle_id"] = pid
            if verbose:
                print(f"\n─── [{i}/{len(gaps)}] proposing for {pid} ───")
            p = self.propose_primitive(
                entry, max_retries=max_retries, verbose=verbose)
            results.append(p)
            if verbose:
                if p.solves_training:
                    mark = "✅"
                    detail = (f"name={p.name} "
                              f"({p.train_matches}/{p.train_total})")
                    if p.test_input_correct is True:
                        detail += " + test_correct"
                    elif p.test_input_correct is False:
                        detail += " but test_wrong"
                else:
                    mark = "🟡" if p.train_matches > 0 else "❌"
                    detail = (f"best={p.train_matches}/{p.train_total} "
                              f"status={p.status} "
                              f"n_attempts={p.n_attempts}")
                    if p.error:
                        detail += f" — {p.error[:100]}"
                print(f"  {mark} {pid}  {detail}  ({p.elapsed_s}s)")

        solved = sum(1 for r in results if r.solves_training)
        return {
            "gap_report": gap_report_path,
            "n_attempted": len(results),
            "n_training_solved": solved,
            "n_test_correct": sum(
                1 for r in results if r.test_input_correct is True),
            "proposals": [r.to_dict() for r in results],
            "status_counts": _counts([r.status for r in results]),
        }


# ----------------------------------------------------------------------------
# Iteration 2: apply a validated proposal to src/transformers/dsl.py
# ----------------------------------------------------------------------------

# Markers in dsl.py that delimit where new ops and their registrations go.
# These are stable anchor strings — if the file layout changes we fail loud
# instead of blindly writing to the wrong place.
_DSL_DISPATCHER_MARKER = (
    "# ---------------------------------------------------------------------------\n"
    "# Dispatcher\n"
    "# ---------------------------------------------------------------------------\n"
)
_DSL_OPS_DECL_PREFIX = (
    "OPS: Dict[str, Callable[[np.ndarray, Dict[str, Any]], np.ndarray]] = {"
)


def _parse_op_name(code: str) -> Optional[str]:
    """Extract '<name>' from a `def _op_<name>(...)` in the proposal code."""
    m = re.search(r"def\s+_op_(\w+)\s*\(", code)
    return m.group(1) if m else None


def _op_params_used(code: str, op_name: Optional[str] = None) -> bool:
    """Whether the `_op_<name>` function in `code` reads its `params` arg.

    Conservative: returns True (i.e. "assume used") on parse error, on
    a missing function, or on any non-trivial AST shape. The point is
    only to catch the obvious "function ignores params entirely" case
    that LLM proposers occasionally emit alongside a search_space the
    detector then dispatches uselessly.

    Skips bodies of nested functions / lambdas — they have their own
    `params` scope and aren't evidence the outer function reads its.
    """
    import ast as _ast
    try:
        tree = _ast.parse(code)
    except Exception:
        return True

    target_name = f"_op_{op_name}" if op_name else None

    def _used_in_body(node: _ast.AST) -> bool:
        # Don't descend into nested function/lambda bodies — they have
        # their own `params` binding.
        if isinstance(node, (_ast.FunctionDef,
                              _ast.AsyncFunctionDef,
                              _ast.Lambda)):
            return False
        if isinstance(node, _ast.Name) and node.id == "params":
            return True
        return any(_used_in_body(c) for c in _ast.iter_child_nodes(node))

    for node in _ast.walk(tree):
        if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            continue
        if target_name is not None and node.name != target_name:
            continue
        if not target_name and not node.name.startswith("_op_"):
            continue
        if not any(a.arg == "params" for a in node.args.args):
            # No params arg → caller has nothing to dispatch through it.
            # Treat as "used" so we don't prune (the search_space would
            # be applying to a different signature entirely).
            return True
        if any(_used_in_body(stmt) for stmt in node.body):
            return True
        return False  # found the target, walked it, no `params` ref
    # No matching function found → don't prune.
    return True


def apply_proposal(proposal: PrimitiveProposal,
                    dsl_path: str = "src/transformers/dsl.py"
                    ) -> Dict[str, Any]:
    """Insert a validated proposal into dsl.py + register in OPS.

    Returns a dict:
      {
        "applied": bool,             # True if new content was produced
        "op_name": str,              # the <name> in _op_<name>
        "new_content": str,          # the full updated file contents
        "original_content": str,     # the pre-edit file contents
        "error": str,                # empty on success
      }

    Does NOT write to disk — the caller decides whether to persist.
    Raises RuntimeError on file-shape issues so bugs fail loud.

    Safety preconditions (all must hold):
      - proposal.solves_training is True (don't land broken code)
      - proposal.code passes the same safety scan as propose_primitive
      - op name matches the `_op_<name>` function def
      - no collision with existing OPS key or existing `_op_<name>` fn
      - resulting file parses as valid Python (ast.parse)
    """
    import ast

    result = {
        "applied": False,
        "op_name": "",
        "new_content": "",
        "original_content": "",
        "error": "",
    }

    if not proposal.solves_training:
        result["error"] = ("refusing to apply: proposal does not solve "
                            f"training ({proposal.train_matches}/"
                            f"{proposal.train_total})")
        return result

    violations = _code_safety_violations(proposal.code)
    if violations:
        result["error"] = f"safety scan: {'; '.join(violations)}"
        return result

    op_name = _parse_op_name(proposal.code)
    if not op_name:
        result["error"] = "no `def _op_<name>(` found in proposal.code"
        return result
    result["op_name"] = op_name

    try:
        original = Path(dsl_path).read_text()
    except Exception as e:
        result["error"] = f"read {dsl_path}: {e}"
        return result
    result["original_content"] = original

    # Collision check — avoid trampling existing primitives.
    if f"def _op_{op_name}(" in original:
        result["error"] = (f"collision: `def _op_{op_name}(` already "
                            f"defined in {dsl_path}")
        return result
    if f'"{op_name}":' in original:
        result["error"] = (f"collision: OPS key \"{op_name}\" already "
                            f"exists in {dsl_path}")
        return result

    # Locate the dispatcher marker.
    disp_idx = original.find(_DSL_DISPATCHER_MARKER)
    if disp_idx == -1:
        raise RuntimeError(
            f"{dsl_path}: could not locate the Dispatcher section marker; "
            f"apply_proposal's file-shape expectations are stale")

    # Locate the OPS-dict opening + its closing brace.
    ops_open_idx = original.find(_DSL_OPS_DECL_PREFIX, disp_idx)
    if ops_open_idx == -1:
        raise RuntimeError(
            f"{dsl_path}: could not locate the OPS dict declaration")
    # The dict ends at the next line that starts with "}" after
    # ops_open_idx. We search line by line.
    ops_close_idx = original.find("\n}\n", ops_open_idx)
    if ops_close_idx == -1:
        raise RuntimeError(
            f"{dsl_path}: could not locate the OPS dict closing brace")
    # ops_close_idx points to the '\n' before '}'; we want to insert
    # just before that newline so the new entry ends up on its own
    # line above the '}'.
    insertion_point_for_ops = ops_close_idx + 1  # start of the '}' line

    # Prepare the op function body with an extra blank line above and
    # below to match surrounding style.
    op_code = proposal.code.rstrip()
    # Most LLM proposals include `import numpy as np` inside the fn;
    # that's harmless since numpy is already imported at module scope
    # in dsl.py, but `import` at module scope would trip the safety
    # scan if we re-ran it post-edit. We keep the code verbatim.
    op_block = f"\n\n{op_code}\n\n"

    # Prepare the OPS entry. Indentation = 4 spaces to match the dict.
    ops_entry = (
        f'    # Auto-applied by LearnerExtender for puzzle '
        f'{proposal.puzzle_id}\n'
        f'    "{op_name}": _op_{op_name},\n'
    )

    # Splice: op_block before the dispatcher marker; ops_entry before
    # the closing brace of OPS.
    new_content = (
        original[:disp_idx]
        + op_block
        + original[disp_idx:insertion_point_for_ops]
        + ops_entry
        + original[insertion_point_for_ops:]
    )

    # Final safety net: the updated file must still parse as Python.
    try:
        ast.parse(new_content)
    except SyntaxError as e:
        result["error"] = f"post-edit syntax error: {e}"
        return result

    result["applied"] = True
    result["new_content"] = new_content
    return result


# ---------------------------------------------------------------------------
# Iteration 2.5: auto-generate a Phase-0 detector and apply to learner.py
# ---------------------------------------------------------------------------

# Landmarks in src/agents/arc_learner.py that we splice around. Like the
# dsl.py anchors, these are stable strings — fail loud if they drift.
# (Pre-#421 these lived in src/agents/learner.py; the split moved them.)
_LEARNER_DETECTOR_INSERTION_ANCHOR = "    def _solve_composition_puzzle(self,"
_LEARNER_INNER_DETECTORS_ANCHOR = "self._solve_seed_ray_fill_puzzle,"
# End marker of the _AUTO_APPLIED_DETECTOR_NAMES class-attribute list.
# apply_detector inserts the new method name on a line just before this.
_LEARNER_AUTO_APPLIED_END_ANCHOR = "# AUTO-APPLIED-DETECTORS-END"


def _trim_rationale_for_comment(rationale: str, limit: int = 200) -> str:
    """Collapse newlines + trim to the last sentence boundary within limit.

    LLM-emitted rationales are often 300+ chars. We embed them as a
    single-line `# {rationale}` in the auto-generated detector. Hard
    truncation at a fixed char count cuts mid-word and looks ugly. This
    helper walks back from the limit to the last `.`, `!`, or `?` and
    cuts there, appending `…` so the truncation is visible. If no
    sentence punctuation is in budget, fall back to char-truncation +
    `…` so the comment still terminates cleanly instead of cutting
    a word in half with no marker.
    """
    cleaned = (rationale or "").replace("\n", " ").strip()
    if not cleaned:
        return "auto-generated detector"
    if len(cleaned) <= limit:
        return cleaned
    # Search the budget window for the last sentence-ending punctuation.
    window = cleaned[:limit]
    cut = max(window.rfind("."), window.rfind("!"), window.rfind("?"))
    if cut > 0:
        return cleaned[:cut + 1] + " …"
    # No sentence boundary in budget — fall back to char-truncate + ellipsis.
    return cleaned[:limit].rstrip() + "…"


def generate_detector_code(op_name: str,
                             search_space: List[Dict[str, Any]],
                             rationale: str = "",
                             source_puzzle_id: str = "") -> str:
    """Build a Phase-0 detector method body as a Python source string.

    The detector signature matches the existing _solve_*_puzzle shape
    (see _solve_seed_ray_fill_puzzle for the reference pattern): it
    takes (self, test_input, train_examples), enumerates the
    search_space, and delegates to self._candidate_from_program which
    owns the training_match check.

    Returns a string with 4-space indentation ready to splice into the
    LearnerAgent class body.
    """
    # Render the search_space as a Python literal. json.dumps gives
    # stable, parseable output for dicts with string/number/list values.
    search_literal = json.dumps(search_space, indent=8)
    # Indent the multiline literal so it lands cleanly at class scope.
    search_literal = search_literal.replace("\n", "\n    ")

    rationale_clean = _trim_rationale_for_comment(
        rationale or "auto-generated detector", limit=200)

    lines = [
        f"    # Auto-generated Phase-0 detector for the {op_name} op,",
        f"    # applied by LearnerExtender for puzzle {source_puzzle_id}.",
        f"    # {rationale_clean}",
        f"    _{op_name.upper()}_SEARCH = {search_literal}",
        "",
        f"    def _solve_{op_name}_puzzle(self,",
        f"                                 test_input: List[List[int]],",
        f"                                 train_examples: List[dict]",
        f"                                 ) -> Optional[Dict[str, Any]]:",
        f'        """Auto-generated detector for the {op_name} primitive.',
        f"",
        f"        Enumerates a small search space of plausible params",
        f"        proposed by the LearnerExtender and delegates to",
        f"        _candidate_from_program for training_match validation.",
        f'        """',
        f"        if not train_examples or not test_input or not test_input[0]:",
        f"            return None",
        f'        # Same-shape contract: bail out on shape change.',
        f'        for ex in train_examples:',
        f'            if (len(ex["input"]) != len(ex["output"])',
        f'                    or len(ex["input"][0])',
        f'                    != len(ex["output"][0])):',
        f'                return None',
        f"        for params in self._{op_name.upper()}_SEARCH:",
        f"            program = [{{",
        f'                "op": "{op_name}",',
        f'                "params": params,',
        f"            }}]",
        f"            cand = self._candidate_from_program(",
        f"                program, test_input, train_examples,",
        f'                source="{op_name}_rule_executor",',
        f'                extras={{"_params": params}},',
        f"            )",
        f'            if cand and cand.get("_training_match"):',
        f"                return cand",
        f"        return None",
        "",
    ]
    return "\n".join(lines)


def apply_detector(proposal: PrimitiveProposal,
                    learner_path: str = "src/agents/arc_learner.py"
                    ) -> Dict[str, Any]:
    """Insert an auto-generated detector into learner.py + register
    in the composition search's inner_detectors list.

    Returns:
      {
        "applied": bool,
        "detector_name": str,     # _solve_<op>_puzzle
        "new_content": str,
        "original_content": str,
        "error": str,
      }

    Skipped (applied=False, no error) when proposal.search_space is
    empty — the op is still reachable via the DSL TEST protocol, just
    without a Phase-0 auto-detector.

    Refuses when:
      - proposal.solves_training is False
      - _solve_<op>_puzzle is already defined
      - the required insertion anchors are missing (fail loud)
    """
    import ast

    result = {
        "applied": False,
        "detector_name": "",
        "new_content": "",
        "original_content": "",
        "error": "",
    }

    if not proposal.solves_training:
        result["error"] = ("refusing to apply detector: proposal does "
                            "not solve training")
        return result

    op_name = _parse_op_name(proposal.code)
    if not op_name:
        result["error"] = "no `def _op_<name>(` found in proposal.code"
        return result

    if not proposal.search_space:
        # Not an error — just nothing to do. The op is applied via
        # apply_proposal; the detector is an optional enhancement.
        result["error"] = "no search_space provided — skipping detector"
        return result

    detector_method = f"_solve_{op_name}_puzzle"
    result["detector_name"] = detector_method

    try:
        original = Path(learner_path).read_text()
    except Exception as e:
        result["error"] = f"read {learner_path}: {e}"
        return result
    result["original_content"] = original

    if f"def {detector_method}(" in original:
        result["error"] = (f"collision: `def {detector_method}(` already "
                            f"defined in {learner_path}")
        return result

    # Locate insertion point for the method.
    insert_idx = original.find(_LEARNER_DETECTOR_INSERTION_ANCHOR)
    if insert_idx == -1:
        raise RuntimeError(
            f"{learner_path}: could not locate the detector insertion "
            f"anchor `{_LEARNER_DETECTOR_INSERTION_ANCHOR}`; "
            f"apply_detector's file-shape expectations are stale")

    # If the op ignores its `params` arg, every search_space entry
    # reaches the same code path. Collapse to a single empty dispatch
    # so the detector doesn't multiply Phase-0 cost for no signal.
    effective_search_space = proposal.search_space
    if (len(effective_search_space) > 1
            and not _op_params_used(proposal.code, op_name)):
        print(f"  ✂️  [Extender] params arg unused in _op_{op_name} — "
              f"collapsing search_space "
              f"{len(effective_search_space)} → 1")
        effective_search_space = [{}]

    # Build and splice in the detector code.
    detector_block = generate_detector_code(
        op_name, effective_search_space,
        rationale=proposal.rationale,
        source_puzzle_id=proposal.puzzle_id)

    new_content = (
        original[:insert_idx]
        + detector_block
        + "\n"
        + original[insert_idx:]
    )

    # Also register in the composition search's inner_detectors list.
    # Anchor: the self._solve_seed_ray_fill_puzzle, line; insert a new
    # self._solve_<op>_puzzle, line right after it.
    inner_anchor = _LEARNER_INNER_DETECTORS_ANCHOR
    inner_idx = new_content.find(inner_anchor)
    if inner_idx == -1:
        raise RuntimeError(
            f"{learner_path}: could not locate inner_detectors anchor "
            f"`{inner_anchor}`")
    # Find the end of that anchor line (the '\n' after it) so we know
    # where to insert the new entry.
    line_end = new_content.find("\n", inner_idx)
    if line_end == -1:
        raise RuntimeError(
            f"{learner_path}: inner_detectors anchor line is malformed")
    # Derive the indentation from the anchor line itself so we match.
    line_start = new_content.rfind("\n", 0, inner_idx) + 1
    indent = new_content[line_start:inner_idx]
    new_entry = f"\n{indent}self.{detector_method},"
    new_content = (
        new_content[:line_end]
        + new_entry
        + new_content[line_end:]
    )

    # Also register in the Phase-0 auto-applied detector list. Without
    # this the detector is only reachable via composition's 2-op search
    # (composition wraps each inner with a first_op, so a primitive
    # that solves the puzzle ALONE is unreachable through that path).
    # Anchor: the # AUTO-APPLIED-DETECTORS-END comment line. Insert a
    # new "<method_name>", line just before it.
    auto_end_idx = new_content.find(_LEARNER_AUTO_APPLIED_END_ANCHOR)
    if auto_end_idx == -1:
        raise RuntimeError(
            f"{learner_path}: could not locate auto-applied end anchor "
            f"`{_LEARNER_AUTO_APPLIED_END_ANCHOR}`; "
            f"apply_detector's file-shape expectations are stale")
    auto_line_start = new_content.rfind("\n", 0, auto_end_idx) + 1
    auto_indent = new_content[auto_line_start:auto_end_idx]
    auto_entry = f'{auto_indent}"{detector_method}",\n'
    new_content = (
        new_content[:auto_line_start]
        + auto_entry
        + new_content[auto_line_start:]
    )

    try:
        ast.parse(new_content)
    except SyntaxError as e:
        result["error"] = f"post-edit syntax error: {e}"
        return result

    result["applied"] = True
    result["new_content"] = new_content
    return result


def commit_proposal_to_branch(proposal: PrimitiveProposal,
                                branch_name: Optional[str] = None,
                                dsl_path: str = "src/transformers/dsl.py",
                                learner_path: str = "src/agents/arc_learner.py",
                                repo_root: Optional[str] = None,
                                apply_detector_too: bool = True,
                                verbose: bool = True
                                ) -> Dict[str, Any]:
    """Apply a proposal and commit on a new branch off current HEAD.

    When `apply_detector_too=True` (default) and the proposal has a
    non-empty search_space, also generates + inserts a Phase-0
    detector into learner.py and registers it in the composition
    search. Both files land in a single commit.

    Returns:
      {
        "applied": bool, "op_name": str, "branch": str,
        "commit_sha": str, "error": str,
        "detector_applied": bool, "detector_name": str,
      }

    Never pushes. The caller can review `git show HEAD` on the
    returned branch and push/open a PR if they approve.
    """
    import subprocess

    apply_result = apply_proposal(proposal, dsl_path=dsl_path)
    out = {
        "applied": False,
        "op_name": apply_result.get("op_name", ""),
        "branch": "",
        "commit_sha": "",
        "error": apply_result.get("error", ""),
        "detector_applied": False,
        "detector_name": "",
    }
    if not apply_result.get("applied"):
        return out

    op_name = apply_result["op_name"]
    branch = (branch_name
              or f"extender/{proposal.puzzle_id}-{op_name}")
    out["branch"] = branch

    # Optionally also apply the detector.
    detector_result = None
    if apply_detector_too and proposal.search_space:
        detector_result = apply_detector(proposal, learner_path=learner_path)
        if detector_result.get("applied"):
            out["detector_applied"] = True
            out["detector_name"] = detector_result["detector_name"]
        elif detector_result.get("error") and \
                "skipping detector" not in detector_result["error"]:
            # Hard failure on detector apply — don't mask it.
            out["error"] = (f"detector apply failed: "
                             f"{detector_result['error']}")
            return out

    cwd = repo_root or "."

    def _git(*args, check=True):
        return subprocess.run(
            ["git", *args], cwd=cwd, check=check,
            capture_output=True, text=True, timeout=60)

    # Pre-flight: worktree cleanliness for the files we're about to edit.
    try:
        diff = _git("diff", "--name-only").stdout
    except subprocess.CalledProcessError as e:
        out["error"] = f"git diff failed: {e.stderr}"
        return out
    dirty = set(diff.splitlines())
    paths_to_touch = [dsl_path]
    if out["detector_applied"]:
        paths_to_touch.append(learner_path)
    conflicts = [p for p in paths_to_touch if p in dirty]
    if conflicts:
        out["error"] = (f"{conflicts} have uncommitted edits; commit or "
                         "stash before applying a proposal")
        return out

    # Branch exists? Fail loud.
    existing = _git("branch", "--list", branch, check=False)
    if existing.stdout.strip():
        out["error"] = f"branch {branch!r} already exists"
        return out

    # Create and checkout the branch.
    try:
        _git("checkout", "-b", branch)
    except subprocess.CalledProcessError as e:
        out["error"] = f"git checkout -b failed: {e.stderr}"
        return out

    # Write the files, stage, commit.
    Path(Path(cwd) / dsl_path).write_text(apply_result["new_content"])
    add_paths = [dsl_path]
    if out["detector_applied"]:
        Path(Path(cwd) / learner_path).write_text(
            detector_result["new_content"])
        add_paths.append(learner_path)

    try:
        for p in add_paths:
            _git("add", p)
        detector_note = ""
        if out["detector_applied"]:
            detector_note = (
                f"\n\nAlso auto-applied Phase-0 detector "
                f"{out['detector_name']} with "
                f"{len(proposal.search_space)} search-space entries. "
                f"The detector is registered in the composition "
                f"search's inner_detectors list."
            )
        elif apply_detector_too and not proposal.search_space:
            detector_note = (
                "\n\nNo Phase-0 detector generated (proposal lacked "
                "a search_space). The new op is reachable via the "
                "DSL TEST protocol."
            )
        commit_msg = (
            f"feat(learner): auto-apply LearnerExtender primitive "
            f"{op_name} for {proposal.puzzle_id}\n\n"
            f"Rationale: {proposal.rationale}\n\n"
            f"Validation: {proposal.train_matches}/"
            f"{proposal.train_total} training pairs + "
            f"test_input_correct={proposal.test_input_correct}"
            f"{detector_note}\n\n"
            f"Auto-applied by LearnerExtender Iteration 2.5 — please "
            f"review before merging."
        )
        _git("commit", "-m", commit_msg)
        sha = _git("rev-parse", "HEAD").stdout.strip()
    except subprocess.CalledProcessError as e:
        out["error"] = f"git commit failed: {e.stderr}"
        return out

    out["applied"] = True
    out["commit_sha"] = sha
    if verbose:
        extra = (f" + detector {out['detector_name']}"
                 if out["detector_applied"] else "")
        print(f"✅ [Extender] applied {op_name}{extra} on branch "
              f"{branch} ({sha[:8]})")
    return out


# ----------------------------------------------------------------------------
# Helpers (internal)
# ----------------------------------------------------------------------------


def _counts(xs):
    from collections import Counter
    return dict(Counter(xs))


def _is_better(a: PrimitiveProposal, b: PrimitiveProposal) -> bool:
    """Rank proposals for the retry loop's best-attempt selection.

    A proposal is 'better' than b if:
      1. It solves training and b doesn't, OR
      2. Tied on solves_training, and has strictly more train_matches, OR
      3. Tied on solves_training + matches, and b has 'exec_error' while
         a has 'evaluated' (running-but-wrong beats crashing).
    """
    if a.solves_training and not b.solves_training:
        return True
    if b.solves_training and not a.solves_training:
        return False
    if a.train_matches > b.train_matches:
        return True
    if a.train_matches < b.train_matches:
        return False
    # Tie-break on status: evaluated > exec_error > parse_error > others
    rank = {"evaluated": 3, "exec_error": 2, "parse_error": 1,
             "no_function": 1}
    return rank.get(a.status, 0) > rank.get(b.status, 0)


# ---------------------------------------------------------------------------
# Cross-batch outcome persistence
# ---------------------------------------------------------------------------
#
# Every extender invocation — full match, partial, zero match, banned,
# error — appends a record to data/learner/extender_proposals.jsonl.
# Append-only by design (see feedback_session_retention.md): we never
# rewrite history, only add to it. Downstream consumers can:
#   - inspect partial-match history per puzzle (does it converge over
#     batches, or stagnate at the same matches/total?)
#   - feed prior-attempt code into a future retry as seed (instead of
#     starting cold each batch)
#   - build a training corpus for whatever supersedes per-puzzle
#     proposing (broader-search, reinforcement loop on the seq2seq, ...)


_DEFAULT_PROPOSAL_LOG = Path("data/learner/extender_proposals.jsonl")


def _classify_outcome(proposal: "PrimitiveProposal") -> str:
    """Map proposal.status + matches into a coarse outcome class.

    Returns one of:
      'full'        — solves all training pairs (status=evaluated, matches=total)
      'partial'     — at least one match but not all (status=evaluated)
      'zero'        — code ran but matched no pairs (status=evaluated, matches=0)
      'banned'      — banned_code (safety scan rejected the proposal)
      'parse_error' — LLM produced unparseable JSON
      'exec_error'  — code ran but raised at runtime
      'other'       — anything else (no_function, llm_error, hook_error, ...)
    """
    s = proposal.status
    if s == "evaluated":
        if proposal.train_total > 0 and proposal.train_matches == proposal.train_total:
            return "full"
        if proposal.train_matches > 0:
            return "partial"
        return "zero"
    if s in ("banned_code", "parse_error", "exec_error"):
        return s.replace("_code", "")  # banned_code → banned
    return "other"


def record_proposal_outcome(
    proposal: "PrimitiveProposal",
    *,
    puzzle_id: str = "",
    batch_tag: Optional[str] = None,
    log_path: Optional[Path] = None,
) -> Path:
    """Append the outcome of one extender invocation to a JSONL log.

    Returns the absolute path written to. The puzzle_id arg overrides
    proposal.puzzle_id when both are set — useful when the caller has
    a more authoritative source.

    Raises on I/O failure: callers who can't tolerate a write failure
    should wrap. The hook in arc_learner.py wraps in try/except so a
    full disk doesn't break the solver.
    """
    from datetime import datetime, timezone
    target = Path(log_path) if log_path else _DEFAULT_PROPOSAL_LOG
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
        "puzzle_id": puzzle_id or proposal.puzzle_id,
        "name": proposal.name,
        "outcome_class": _classify_outcome(proposal),
        "status": proposal.status,
        "train_matches": proposal.train_matches,
        "train_total": proposal.train_total,
        "n_attempts": proposal.n_attempts,
        "elapsed_s": proposal.elapsed_s,
        "code": proposal.code,
        "params_for_puzzle": proposal.params_for_puzzle,
        "search_space": proposal.search_space,
        "rationale": proposal.rationale,
        "error": proposal.error,
        "batch_tag": batch_tag,
    }
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return target.resolve()


def read_proposal_outcomes(
    *,
    log_path: Optional[Path] = None,
    puzzle_id: Optional[str] = None,
    outcome_class: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load and optionally filter previously-recorded outcomes.

    Filters compose: passing both puzzle_id and outcome_class returns
    records that match both. Returns an empty list if the log doesn't
    exist (a fresh repo with no batches run yet).
    """
    target = Path(log_path) if log_path else _DEFAULT_PROPOSAL_LOG
    if not target.exists():
        return []
    out: List[Dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue   # skip a corrupted line rather than fail the read
            if puzzle_id is not None and rec.get("puzzle_id") != puzzle_id:
                continue
            if outcome_class is not None \
                    and rec.get("outcome_class") != outcome_class:
                continue
            out.append(rec)
    return out
