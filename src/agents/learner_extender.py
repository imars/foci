"""LearnerExtender — primitive proposer (Iteration 1).

Consumes the primitive_gap entries from a gap report (see
scripts/mine_gaps.py) and asks an LLM to propose a new DSL primitive
for each, validating the proposal directly against training pairs
without mutating the codebase.

**What this is:** a *proposer*, not a mutator. Output is a structured
report of which gap puzzles yielded to LLM-proposed code. This is the
forcing-function signal for whether full codebase mutation
(Iteration 2) is worth building.

**What this is NOT** (see project_learner_extender.md for the full
spec — Track 2 Iteration 2 and 3):
  - No edits to dsl.py or learner.py
  - No git commit / branch creation
  - No full Anthropic tool-use agent loop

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


# Patterns we refuse to exec. Not exhaustive — a motivated prompt
# injection could evade these. Treat as speed-bump, not fortress.
_BANNED_CODE_PATTERNS = [
    re.compile(r"\bimport\s+(?!numpy\b|np\b)", re.MULTILINE),
    re.compile(r"\bfrom\s+(?!numpy\b)"),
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
    """Result of one LLM proposal, fully serializable for the report."""
    puzzle_id: str
    name: str = ""
    rationale: str = ""
    params_for_puzzle: Dict[str, Any] = field(default_factory=dict)
    code: str = ""
    # Outcome
    status: str = "pending"   # pending | parse_error | banned_code |
                               # exec_error | no_function | runtime_error
                               # | invalid_output | evaluated
    error: str = ""
    train_matches: int = 0
    train_total: int = 0
    test_input_correct: Optional[bool] = None  # if we also ran on test
    elapsed_s: float = 0.0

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
- numpy ONLY. No other imports. No file I/O, no subprocess, no os/sys.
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
  "params_for_puzzle": {{"<param_name>": <json_value>, ...}}
}}

The `code` field should be a single Python function definition as a
string (with \\n for newlines). `params_for_puzzle` is what to pass
to params= when calling the function on THIS puzzle's inputs.
"""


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


def _code_safety_violations(code: str) -> List[str]:
    """Return a list of banned pattern descriptions found in the code."""
    hits: List[str] = []
    for pat in _BANNED_CODE_PATTERNS:
        m = pat.search(code)
        if m:
            hits.append(f"{pat.pattern} (matched {m.group(0)!r})")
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

    Returns (status, error_msg, matches, total, fn_name).
    """
    import numpy as np

    # Static safety scan first
    violations = _code_safety_violations(code)
    if violations:
        return ("banned_code", "; ".join(violations), 0, 0, "")

    # Restricted namespace — only numpy + builtins
    namespace: Dict[str, Any] = {"np": np, "numpy": np,
                                   "__builtins__": __builtins__}
    try:
        compiled = compile(code, "<proposed_primitive>", "exec")
        exec(compiled, namespace)
    except Exception as e:
        return ("exec_error", f"{type(e).__name__}: {e}", 0, 0, "")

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
                0, 0, "")

    matches = 0
    total = len(train_pairs)
    for pair in train_pairs:
        try:
            inp = np.array(pair["input"], dtype=np.int64)
            expected = np.array(pair["output"], dtype=np.int64)
            out = fn(inp.copy(), dict(params))
            out_arr = np.asarray(out)
            if out_arr.shape == expected.shape \
                    and np.array_equal(out_arr, expected):
                matches += 1
        except Exception:
            # Any exception on this pair counts as a miss; continue so
            # we get a full tally (useful when the function matches 2/3
            # — that's better signal than "crashes").
            continue

    return ("evaluated", "", matches, total, fn_name)


def _run_on_test(code: str, params: dict,
                  test_input, test_expected) -> Optional[bool]:
    """Run the proposed code on the held-out test input if we have
    expected output. Returns True/False or None if evaluation failed."""
    import numpy as np
    namespace: Dict[str, Any] = {"np": np, "numpy": np,
                                   "__builtins__": __builtins__}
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
        out = fn(inp.copy(), dict(params))
        exp = np.array(test_expected, dtype=np.int64)
        out_arr = np.asarray(out)
        return (out_arr.shape == exp.shape
                and bool(np.array_equal(out_arr, exp)))
    except Exception:
        return False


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
        return _PROMPT_TEMPLATE.format(
            puzzle_id=puzzle_entry.get("puzzle_id", "?"),
            training_pairs_text=_format_training_pairs(
                puzzle_entry.get("train_pairs", [])),
            rule_description=puzzle_entry.get("rule_description",
                                                "(none)")[:300],
            any_shape_change=mech.get("any_shape_change", "?"),
            avg_size_ratio=mech.get("avg_size_ratio", "?"),
            max_new_colors=mech.get("max_new_colors", "?"),
        )

    def propose_primitive(self, puzzle_entry: dict) -> PrimitiveProposal:
        """Prompt the LLM for one primitive proposal + validate it."""
        pid = puzzle_entry.get("puzzle_id", "?")
        proposal = PrimitiveProposal(puzzle_id=pid)
        t0 = time.time()

        prompt = self._build_prompt(puzzle_entry)
        try:
            response = self.llm.invoke(prompt)
            text = (response.content if hasattr(response, "content")
                    else str(response))
        except Exception as e:
            proposal.status = "llm_error"
            proposal.error = f"{type(e).__name__}: {e}"
            proposal.elapsed_s = round(time.time() - t0, 2)
            return proposal

        parsed = _extract_json(text)
        if parsed is None:
            proposal.status = "parse_error"
            proposal.error = f"no JSON object in response (len={len(text)})"
            proposal.elapsed_s = round(time.time() - t0, 2)
            return proposal

        proposal.name = parsed.get("name", "")
        proposal.rationale = parsed.get("rationale", "")
        proposal.code = parsed.get("code", "")
        proposal.params_for_puzzle = parsed.get("params_for_puzzle", {}) or {}

        if not proposal.code:
            proposal.status = "parse_error"
            proposal.error = "proposal missing 'code' field"
            proposal.elapsed_s = round(time.time() - t0, 2)
            return proposal

        status, err, matches, total, _fn_name = _evaluate_code(
            proposal.code, proposal.params_for_puzzle,
            puzzle_entry.get("train_pairs", []))
        proposal.status = status
        proposal.error = err
        proposal.train_matches = matches
        proposal.train_total = total

        # Optional: if the puzzle_entry has a test input + expected,
        # also check held-out generalization.
        test = puzzle_entry.get("test_pair")
        if proposal.solves_training and test is not None:
            proposal.test_input_correct = _run_on_test(
                proposal.code, proposal.params_for_puzzle,
                test.get("input"), test.get("output"))

        proposal.elapsed_s = round(time.time() - t0, 2)
        return proposal

    def run_over_gap_report(self,
                             gap_report_path: str,
                             limit: Optional[int] = None,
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
            p = self.propose_primitive(entry)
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
                    mark = "❌"
                    detail = f"status={p.status}"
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


def _counts(xs):
    from collections import Counter
    return dict(Counter(xs))
