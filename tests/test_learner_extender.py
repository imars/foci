"""Tests for LearnerExtender — primitive proposer."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.agents.learner_extender import (
    LearnerExtender,
    PrimitiveProposal,
    _ProposalTimeoutError,
    _code_safety_violations,
    _detect_stagnation,
    _extract_json,
    _evaluate_code,
    _format_pair_diff,
    _format_per_pair_feedback,
    _format_prior_attempts,
    _op_params_used,
    _parse_op_name,
    _proposal_exec_timeout,
    _resolve_stagnation_threshold,
    _run_on_test,
    _trim_rationale_for_comment,
    apply_proposal,
    apply_detector,
    generate_detector_code,
)


# ---------- JSON extraction ----------


def test_extract_json_bare():
    parsed = _extract_json('{"a": 1, "b": "x"}')
    assert parsed == {"a": 1, "b": "x"}


def test_extract_json_with_fenced_block():
    text = '```json\n{"a": 1}\n```'
    assert _extract_json(text) == {"a": 1}


def test_extract_json_with_prose_around():
    text = 'Here is my answer:\n{"code": "def f(): pass"}\nHope this helps!'
    parsed = _extract_json(text)
    assert parsed == {"code": "def f(): pass"}


def test_extract_json_no_json_returns_none():
    assert _extract_json("no braces here") is None


def test_extract_json_nested_objects():
    text = '{"outer": {"inner": [1, 2, 3]}, "other": "x"}'
    assert _extract_json(text) == {"outer": {"inner": [1, 2, 3]}, "other": "x"}


# ---------- safety scan ----------


def test_safety_rejects_os_import():
    v = _code_safety_violations("import os\nos.system('rm -rf /')")
    assert v  # non-empty


def test_safety_rejects_dunder():
    v = _code_safety_violations("x = obj.__class__")
    assert any("__" in s for s in v)


def test_safety_rejects_open():
    v = _code_safety_violations("f = open('/etc/passwd')")
    assert v


def test_safety_rejects_subprocess():
    v = _code_safety_violations("import subprocess\nsubprocess.run(['ls'])")
    assert v


def test_safety_rejects_from_import_non_numpy():
    v = _code_safety_violations("from os import system")
    assert v


def test_safety_allows_numpy_import():
    v = _code_safety_violations(
        "import numpy as np\ndef _op_f(g, p):\n    return g.copy()")
    assert not v


def test_safety_allows_numpy_usage_without_import():
    # The extender's namespace has np pre-loaded, so code can skip the
    # import. Should not trigger any banned pattern.
    v = _code_safety_violations(
        "def _op_f(g, p):\n    return np.fliplr(g)")
    assert not v


# ---------- comments + strings should not trip the safety scan ----------
# Regression: PR #449 verification batch had two proposals (spiral_maze,
# periodic_row_fill) banned because "# Start from the top-left corner"
# tripped the `from` regex. Comments/strings are non-code and must not
# expose words to the regex.


def test_safety_ignores_from_in_comment():
    v = _code_safety_violations(
        "def _op_f(g, p):\n"
        "    # Start from the top-left corner\n"
        "    return g.copy()")
    assert not v, f"comment-only 'from' should not ban: {v}"


def test_safety_ignores_import_in_comment():
    v = _code_safety_violations(
        "def _op_f(g, p):\n"
        "    # important note: do not import os\n"
        "    return g.copy()")
    assert not v, f"comment-only 'import' should not ban: {v}"


def test_safety_ignores_open_in_docstring():
    v = _code_safety_violations(
        'def _op_f(g, p):\n'
        '    """Open the grid and flip it."""\n'
        '    return g.copy()')
    assert not v, f"docstring-only 'open' should not ban: {v}"


def test_safety_ignores_dunder_in_string_literal():
    v = _code_safety_violations(
        'def _op_f(g, p):\n'
        '    msg = "use __init__ for setup"\n'
        '    return g.copy()')
    assert not v, f"string-only dunder should not ban: {v}"


def test_safety_ignores_os_path_in_string():
    v = _code_safety_violations(
        'def _op_f(g, p):\n'
        '    label = "uses os.path internally"\n'
        '    return g.copy()')
    assert not v, f"string-only os.path mention should not ban: {v}"


def test_safety_still_catches_real_import_with_decoy_comment():
    # Comment shouldn't shield real code on the next line.
    v = _code_safety_violations(
        "# from numpy is fine, anything else is not\n"
        "from os import system\n"
        "def _op_f(g, p):\n"
        "    return g")
    assert v, "real `from os import system` must still ban"


def test_safety_still_catches_open_call_after_comment():
    v = _code_safety_violations(
        "def _op_f(g, p):\n"
        "    # Just opening a file briefly\n"
        "    f = open('/etc/passwd')\n"
        "    return g")
    assert v, "real open() call must still ban"


def test_safety_catches_dunder_inside_fstring_expression():
    # f-string literal text is stripped, but the {expr} parts are real
    # code and must still be scanned. __import__ in an interpolation is
    # the canonical sandbox-escape pattern.
    v = _code_safety_violations(
        'def _op_f(g, p):\n'
        '    s = f"{__import__(\'os\')}"\n'
        '    return g')
    assert v, "f-string expression with dunder must still ban"


def test_safety_handles_unparseable_input_gracefully():
    # Tokenize failures fall back to scanning raw source. We accept
    # the historical false-positive risk in this rare case rather than
    # silently passing all unparseable input.
    v = _code_safety_violations("def _op_f(:\n    return")
    # Should not raise; result content is incidental.
    assert isinstance(v, list)


# ---------- scipy.ndimage allowlist ----------
# 2026-04-30 verification batch had a viable mirror_components_axis
# proposal banned because it used `from scipy.ndimage import label`.
# scipy.ndimage is now allowlisted (it's pure-array numerics — no
# file-I/O or C-ext surface like scipy.io / scipy.linalg).


def test_safety_allows_scipy_ndimage_import():
    v = _code_safety_violations(
        "import scipy.ndimage\n"
        "def _op_f(g, p):\n"
        "    labeled, n = scipy.ndimage.label(g != 0)\n"
        "    return g")
    assert not v, f"`import scipy.ndimage` must not ban: {v}"


def test_safety_allows_from_scipy_ndimage_import():
    v = _code_safety_violations(
        "from scipy.ndimage import label\n"
        "def _op_f(g, p):\n"
        "    return g")
    assert not v, f"`from scipy.ndimage import label` must not ban: {v}"


def test_safety_allows_scipy_ndimage_aliased():
    v = _code_safety_violations(
        "import scipy.ndimage as ndi\n"
        "def _op_f(g, p):\n"
        "    return g")
    assert not v


def test_safety_still_bans_broad_scipy_import():
    """`import scipy` (without .ndimage) is still banned — that exposes
    scipy.io, scipy.linalg, etc. via attribute access once submodules
    happen to be loaded."""
    v = _code_safety_violations("import scipy")
    assert v


def test_safety_still_bans_other_scipy_submodules():
    for line in (
            "import scipy.io",
            "import scipy.linalg",
            "import scipy.fft",
            "from scipy.io import loadmat",
            "from scipy.linalg import inv",
    ):
        v = _code_safety_violations(line)
        assert v, f"`{line}` should still ban"


def test_evaluate_code_runs_with_scipy_ndimage():
    """End-to-end: a proposal that uses scipy.ndimage.label to find
    connected components should execute cleanly under the new
    namespace."""
    code = (
        "def _op_count_components(grid, params):\n"
        "    mask = (grid != 0).astype(int)\n"
        "    _, n = scipy.ndimage.label(mask)\n"
        "    out = grid.copy()\n"
        "    out[0, 0] = n\n"
        "    return out\n"
    )
    train = [_pair(
        [[1, 0, 1], [0, 0, 0], [1, 1, 0]],
        # 2 connected components, but cell (0,0)=1 stays 1 because
        # we're testing the path runs, not the semantics
        [[1, 0, 1], [0, 0, 0], [1, 1, 0]],
    )]
    status, err, matches, total, name, _pp = _evaluate_code(
        code, {}, train)
    # We don't care if it matches the (intentionally-bogus) expected
    # output; we care that the exec runs without exec_error.
    assert status == "evaluated", f"unexpected: status={status} err={err}"
    assert name == "_op_count_components"


def test_evaluate_code_blocks_scipy_io_at_runtime():
    """If somehow scipy.io reached the namespace, calling it must
    AttributeError off the stub. Defense-in-depth — the regex should
    have caught the import already, but if a future regex bug let
    `import scipy.io` through, the namespace still wouldn't expose
    the attribute."""
    # The regex blocks `import scipy.io` outright. We test the stub's
    # AttributeError shape directly so future regex changes don't
    # silently widen the surface.
    from src.agents.learner_extender import _build_proposal_namespace
    ns = _build_proposal_namespace()
    scipy = ns.get("scipy")
    if scipy is None:
        pytest.skip("scipy not installed in test env")
    assert hasattr(scipy, "ndimage")
    assert not hasattr(scipy, "io")
    assert not hasattr(scipy, "linalg")


def test_safety_allows_from_scipy_import_ndimage():
    """`from scipy import ndimage` is semantically equivalent to
    `import scipy.ndimage` and must pass. Caught by AST checker —
    pure regex can't reliably distinguish this from `from scipy
    import io`."""
    v = _code_safety_violations(
        "from scipy import ndimage\n"
        "def _op_f(g, p):\n"
        "    labeled, n = ndimage.label(g != 0)\n"
        "    return g")
    assert not v, f"`from scipy import ndimage` must not ban: {v}"


def test_safety_bans_from_scipy_import_other():
    """`from scipy import io` (and other submodules) must still ban —
    only ndimage is allowlisted under the scipy umbrella."""
    for line in (
            "from scipy import io",
            "from scipy import linalg",
            "from scipy import fft",
    ):
        v = _code_safety_violations(line)
        assert v, f"`{line}` must ban"


def test_safety_bans_from_scipy_multi_import_with_io():
    """`from scipy import ndimage, io` is the regex-bypass case the
    AST checker exists to catch — even though `ndimage` is
    allowlisted, `io` in the same statement must trigger a violation."""
    v = _code_safety_violations("from scipy import ndimage, io")
    assert v
    assert any("io" in h for h in v), (
        "violation should call out the `io` part: " + str(v))


def test_safety_allows_aliased_from_scipy_import():
    """`from scipy import ndimage as ndi` keeps allowlist semantics."""
    v = _code_safety_violations(
        "from scipy import ndimage as ndi\n"
        "def _op_f(g, p):\n"
        "    return g")
    assert not v


def test_historical_4938f0c2_proposal_now_passes_scan():
    """PR #449 verification batch had this exact proposal banned. The
    point of the scipy.ndimage allowlist is that it now passes the scan."""
    code = (
        "def _op_mirror_components_axis(grid, params):\n"
        "    import numpy as np\n"
        "    return grid\n"
        "\n"
        "def find_bbox(mask):\n"
        "    rows = np.any(mask, axis=1)\n"
        "    return rows\n"
        "\n"
        "def label(mask):\n"
        "    from scipy.ndimage import label as scipy_label\n"
        "    labeled, num_features = scipy_label(mask)\n"
        "    return labeled, num_features\n"
    )
    v = _code_safety_violations(code)
    assert not v, (
        "the actual #449 batch's banned proposal must now pass: "
        f"{v}")


# ---------- code evaluation ----------


def _pair(inp, out):
    return {"input": inp, "output": out}


def test_evaluate_code_identity():
    code = "def _op_identity(grid, params):\n    return grid"
    train = [_pair([[1, 2], [3, 4]], [[1, 2], [3, 4]])]
    status, err, matches, total, name, _per_pair = _evaluate_code(code, {}, train)
    assert status == "evaluated"
    assert matches == 1
    assert total == 1
    assert name == "_op_identity"


def test_evaluate_code_flip_h():
    code = (
        "def _op_flip(grid, params):\n"
        "    return np.fliplr(grid)\n"
    )
    train = [
        _pair([[1, 2], [3, 4]], [[2, 1], [4, 3]]),
        _pair([[5, 6, 7]], [[7, 6, 5]]),
    ]
    status, err, matches, total, _, _pp = _evaluate_code(code, {}, train)
    assert status == "evaluated"
    assert matches == 2


def test_evaluate_partial_match():
    # Code that correctly handles first pair but not second
    code = (
        "def _op_x(grid, params):\n"
        "    return grid  # identity — only works when output == input\n"
    )
    train = [
        _pair([[1]], [[1]]),             # identity → match
        _pair([[1]], [[2]]),             # identity → miss
    ]
    _, _, matches, total, _, _pp = _evaluate_code(code, {}, train)
    assert matches == 1
    assert total == 2


def test_evaluate_exec_error():
    code = "def _op_broken(grid, params):\n    syntax ??? error"
    status, err, matches, total, name, per_pair = _evaluate_code(code, {}, [])
    assert status == "exec_error"
    assert "Error" in err or "error" in err


def test_evaluate_banned_code_blocked():
    code = (
        "import os\n"
        "def _op_bad(grid, params):\n"
        "    os.system('echo hi')\n"
        "    return grid\n"
    )
    status, err, matches, total, name, per_pair = _evaluate_code(code, {}, [])
    assert status == "banned_code"
    assert "import" in err or "os." in err


def test_evaluate_no_function():
    code = "x = 5"
    status, *rest = _evaluate_code(code, {}, [])
    assert status == "no_function"


def test_evaluate_runtime_exception_is_miss_not_crash():
    # Code that raises on the grid — should not crash, just miss.
    code = (
        "def _op_raiser(grid, params):\n"
        "    raise ValueError('nope')\n"
    )
    train = [_pair([[1]], [[1]])]
    status, err, matches, total, _, _pp = _evaluate_code(code, {}, train)
    assert status == "evaluated"
    assert matches == 0
    assert total == 1


def test_evaluate_params_pass_through():
    code = (
        "def _op_add(grid, params):\n"
        "    return grid + params.get('k', 0)\n"
    )
    train = [_pair([[1, 2]], [[3, 4]])]
    _, _, matches, _, _, _pp = _evaluate_code(code, {"k": 2}, train)
    assert matches == 1


# ---------- LearnerExtender ----------


def _fake_llm(response_text):
    m = MagicMock()
    ai = MagicMock()
    ai.content = response_text
    m.invoke.return_value = ai
    return m


def test_propose_primitive_success():
    """LLM returns a good proposal → solves_training is True."""
    proposal_json = json.dumps({
        "name": "flip_h_proposal",
        "rationale": "It's a horizontal flip.",
        "code": "def _op_flip_h_proposal(grid, params):\n"
                 "    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "fake001",
        "train_pairs": [
            {"input": [[1, 2]], "output": [[2, 1]]},
            {"input": [[3, 4, 5]], "output": [[5, 4, 3]]},
        ],
        "rule_description": "flip horizontally",
    })
    assert result.status == "evaluated"
    assert result.train_matches == 2
    assert result.train_total == 2
    assert result.solves_training is True
    assert result.name == "flip_h_proposal"


def test_propose_primitive_parse_error():
    ext = LearnerExtender(_fake_llm("not json at all"))
    result = ext.propose_primitive({
        "puzzle_id": "p1",
        "train_pairs": [{"input": [[1]], "output": [[1]]}],
    })
    assert result.status == "parse_error"
    assert not result.solves_training


def test_propose_primitive_banned_code():
    proposal_json = json.dumps({
        "name": "evil",
        "rationale": "",
        "code": "import os\ndef _op_evil(g, p):\n    os.system('x')\n    return g",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "p1",
        "train_pairs": [{"input": [[1]], "output": [[1]]}],
    })
    assert result.status == "banned_code"
    assert not result.solves_training


def test_propose_primitive_llm_error():
    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("connection refused")
    ext = LearnerExtender(broken)
    result = ext.propose_primitive({
        "puzzle_id": "p1",
        "train_pairs": [{"input": [[1]], "output": [[1]]}],
    })
    assert result.status == "llm_error"
    assert "connection" in result.error.lower()


def test_run_over_gap_report_limit(tmp_path):
    """Smoke test the batch path with limit=2."""
    gap_report = {
        "puzzles": {
            f"puzzle_{i}": {
                "category": "primitive_gap",
                "mechanical": {"any_shape_change": False,
                                "avg_size_ratio": 1.0,
                                "max_new_colors": 0},
                "rule_description": "fake",
                "train_pairs": [{"input": [[1]], "output": [[1]]}],
            }
            for i in range(5)
        }
    }
    report_path = tmp_path / "gap.json"
    report_path.write_text(json.dumps(gap_report))

    # Identity returns the first-row's first value as a fixed cell — 5/5 won't solve.
    proposal_json = json.dumps({
        "name": "id",
        "rationale": "trivial",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    out = ext.run_over_gap_report(str(report_path), limit=2, verbose=False)
    assert out["n_attempted"] == 2
    assert out["n_training_solved"] == 2  # identity solves [[1]] → [[1]]
    assert len(out["proposals"]) == 2


def test_proposal_serializable():
    p = PrimitiveProposal(puzzle_id="x", name="n", rationale="r",
                           code="def f(): pass",
                           train_matches=1, train_total=1,
                           status="evaluated")
    d = p.to_dict()
    assert d["puzzle_id"] == "x"
    # Round-trips through json cleanly
    assert json.loads(json.dumps(d)) == d


# ---------- Per-pair output + retry loop ----------


def test_evaluate_returns_per_pair_outputs():
    code = "def _op_id(grid, params):\n    return grid"
    train = [
        _pair([[1, 2]], [[1, 2]]),  # matches
        _pair([[3, 4]], [[4, 3]]),  # misses (identity vs flip)
    ]
    status, err, matches, total, name, per_pair = _evaluate_code(
        code, {}, train)
    assert status == "evaluated"
    assert len(per_pair) == 2
    assert per_pair[0]["matched"] is True
    assert per_pair[0]["output"] == [[1, 2]]
    assert per_pair[1]["matched"] is False
    assert per_pair[1]["output"] == [[3, 4]]  # identity output


def test_evaluate_per_pair_captures_runtime_error():
    code = (
        "def _op_x(grid, params):\n"
        "    if grid.shape == (1, 1):\n"
        "        raise ValueError('nope')\n"
        "    return grid\n"
    )
    train = [_pair([[1]], [[1]]), _pair([[2, 3]], [[2, 3]])]
    _, _, matches, _, _, per_pair = _evaluate_code(code, {}, train)
    assert matches == 1  # second pair matches
    assert per_pair[0]["matched"] is False
    assert "ValueError" in per_pair[0]["error"]
    assert per_pair[0]["output"] is None
    assert per_pair[1]["matched"] is True


def _sequential_llm(responses):
    """Build a mock whose .invoke() returns each response in order."""
    m = MagicMock()
    ais = []
    for r in responses:
        ai = MagicMock()
        ai.content = r
        ais.append(ai)
    m.invoke.side_effect = ais
    return m


def test_retry_loop_corrects_partial_match():
    """First proposal is identity (partial), retry proposes flip (full)."""
    attempt1 = json.dumps({
        "name": "id", "rationale": "identity",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    attempt2 = json.dumps({
        "name": "flip", "rationale": "oh it's a flip",
        "code": "def _op_flip(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_sequential_llm([attempt1, attempt2]))
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [
            _pair([[1, 2]], [[2, 1]]),
            _pair([[3, 4]], [[4, 3]]),
        ],
    }, max_retries=2)
    assert result.solves_training is True
    assert result.n_attempts == 2
    assert result.name == "flip"
    # Both attempts recorded
    assert len(result.attempts) == 2
    assert result.attempts[0]["matches"] == 0
    assert result.attempts[1]["matches"] == 2


def test_retry_loop_stops_at_first_solve():
    """First proposal is correct → no retry."""
    attempt1 = json.dumps({
        "name": "flip", "rationale": "flip",
        "code": "def _op_flip(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    never_called = json.dumps({"name": "x", "code": "x"})
    llm = _sequential_llm([attempt1, never_called])
    ext = LearnerExtender(llm)
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],
    }, max_retries=3)
    assert result.solves_training is True
    assert result.n_attempts == 1
    # The second response should not have been consumed
    assert llm.invoke.call_count == 1


def test_retry_loop_exhausts_without_solve_returns_best():
    """All 3 attempts fail; result is the BEST (most matches)."""
    bad = json.dumps({
        "name": "bad", "rationale": "",
        "code": "def _op_bad(grid, params):\n    return grid * 0",
        "params_for_puzzle": {},
    })
    partial = json.dumps({
        "name": "partial", "rationale": "",
        "code": "def _op_partial(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    another_bad = json.dumps({
        "name": "bad2", "rationale": "",
        "code": "def _op_bad2(grid, params):\n    return np.zeros_like(grid)",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_sequential_llm([bad, partial, another_bad]))
    # 2 train pairs — flip solves one, not the other
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [
            _pair([[1, 2]], [[2, 1]]),   # flip matches
            _pair([[3, 4]], [[3, 4]]),   # identity matches but flip doesn't
        ],
    }, max_retries=2)
    assert not result.solves_training
    assert result.n_attempts == 3
    # Best attempt should be the 'partial' flip (1 match), not the
    # zero-grid attempts (0 matches each).
    assert result.train_matches == 1
    assert result.name == "partial"
    assert len(result.attempts) == 3


def test_retry_does_not_fire_on_banned_code():
    """banned_code is NOT retriable — asking again risks repeat pattern."""
    banned = json.dumps({
        "name": "evil",
        "code": "import os\ndef _op_evil(g, p):\n    os.system('x')\n    return g",
        "params_for_puzzle": {},
    })
    never = json.dumps({"name": "x", "code": "x"})
    llm = _sequential_llm([banned, never])
    ext = LearnerExtender(llm)
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1]], [[1]])],
    }, max_retries=2)
    assert result.status == "banned_code"
    assert result.n_attempts == 1
    assert llm.invoke.call_count == 1


def test_retry_does_not_fire_on_llm_error():
    """LLM connection errors shouldn't trigger another LLM call
    immediately — bail and report."""
    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("connection refused")
    ext = LearnerExtender(broken)
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1]], [[1]])],
    }, max_retries=3)
    assert result.status == "llm_error"
    assert result.n_attempts == 1


def test_retry_fires_on_exec_error_recovers():
    """Attempt 1 crashes; attempt 2 fixes it."""
    broken_attempt = json.dumps({
        "name": "bad", "rationale": "",
        "code": "def _op_bad(grid, params):\n    raise RuntimeError('x')",
        "params_for_puzzle": {},
    })
    good_attempt = json.dumps({
        "name": "id", "rationale": "identity",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_sequential_llm([broken_attempt, good_attempt]))
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1]], [[1]])],
    }, max_retries=2)
    # Identity on runtime-exception code → 0/1 matches (status is
    # 'evaluated' because the function is defined, it just raises).
    # After retry with good code → 1/1 match, solves_training.
    assert result.solves_training
    assert result.n_attempts == 2


# ---------- Iteration 2: apply_proposal ----------


_MINI_DSL = (
    "from __future__ import annotations\n"
    "from typing import Any, Callable, Dict, List\n"
    "import numpy as np\n"
    "\n"
    "\n"
    "def _op_flip_h(grid, params):\n"
    "    return np.fliplr(grid)\n"
    "\n"
    "\n"
    "# ---------------------------------------------------------------------------\n"
    "# Dispatcher\n"
    "# ---------------------------------------------------------------------------\n"
    "\n"
    'OPS: Dict[str, Callable[[np.ndarray, Dict[str, Any]], np.ndarray]] = {\n'
    '    "flip_h": _op_flip_h,\n'
    "}\n"
    "\n"
    "\n"
    "def dsl_apply(program, grid):\n"
    "    arr = np.array(grid, dtype=np.int64)\n"
    "    for op in program:\n"
    "        arr = OPS[op['op']](arr, op.get('params', {}))\n"
    "    return arr.tolist()\n"
)


def _make_solved_proposal(code, name_override=None):
    """Build a PrimitiveProposal that claims solves_training=True."""
    return PrimitiveProposal(
        puzzle_id="test001",
        name=name_override or "auto_primitive",
        rationale="test",
        code=code,
        params_for_puzzle={},
        status="evaluated",
        train_matches=3,
        train_total=3,
    )


def test_parse_op_name_simple():
    assert _parse_op_name("def _op_foo(grid, params):\n    return grid") == "foo"


def test_parse_op_name_with_types():
    code = "def _op_bar(grid: np.ndarray, params: dict) -> np.ndarray:\n    pass"
    assert _parse_op_name(code) == "bar"


def test_parse_op_name_none_on_bare_function():
    assert _parse_op_name("def f(g, p):\n    return g") is None


def test_apply_proposal_refuses_unsolved(tmp_path):
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    p = PrimitiveProposal(puzzle_id="p", code="def _op_x(g, p):\n    return g",
                           status="evaluated", train_matches=2, train_total=3)
    assert not p.solves_training
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is False
    assert "does not solve training" in result["error"]
    # File untouched
    assert dsl.read_text() == _MINI_DSL


def test_apply_proposal_refuses_banned_code(tmp_path):
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    code = "import os\ndef _op_bad(g, p):\n    os.system('x')\n    return g"
    p = _make_solved_proposal(code, name_override="bad")
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is False
    assert "safety" in result["error"].lower()
    assert dsl.read_text() == _MINI_DSL


def test_apply_proposal_refuses_on_collision_op_def(tmp_path):
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    # _op_flip_h already exists in _MINI_DSL
    code = "def _op_flip_h(g, p):\n    return g"
    p = _make_solved_proposal(code)
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is False
    assert "collision" in result["error"]


def test_apply_proposal_refuses_on_collision_ops_key(tmp_path):
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    # OPS already has "flip_h" key; proposing a function with a different
    # but colliding name wouldn't trigger this branch unless the key itself
    # collides. Here we use a code with a NEW fn name but the key collides.
    code = (
        "def _op_other_flip_h(g, p):\n"
        "    return g\n"
    )
    # This wouldn't collide normally; but the OPS key match looks for
    # '"<name>":'. Use a name that happens to be in OPS.
    # Simpler: write a function whose name is new but matches an OPS key string.
    # For this test, reuse "flip_h" as the function suffix — collision on def.
    p = _make_solved_proposal(code)
    # fn is _op_other_flip_h, OPS has "flip_h" — no def collision, no key
    # collision. So this SHOULD apply. Demonstrates the inverse path.
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is True
    assert result["op_name"] == "other_flip_h"


def test_apply_proposal_happy_path(tmp_path):
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    code = (
        "def _op_my_identity(grid, params):\n"
        "    return grid\n"
    )
    p = _make_solved_proposal(code, name_override="my_identity")
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is True
    assert result["op_name"] == "my_identity"
    new_content = result["new_content"]
    assert "def _op_my_identity(" in new_content
    assert '"my_identity": _op_my_identity,' in new_content
    # Function is above the Dispatcher marker
    fn_idx = new_content.find("def _op_my_identity(")
    disp_idx = new_content.find("# Dispatcher")
    assert fn_idx < disp_idx
    # Key registration is before the closing brace
    key_idx = new_content.find('"my_identity": _op_my_identity,')
    close_idx = new_content.find("\n}", key_idx)
    assert key_idx < close_idx < new_content.find("def dsl_apply")


def test_apply_proposal_produces_parseable_python(tmp_path):
    """The new file must still parse as valid Python."""
    import ast
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    code = (
        "def _op_valid(grid, params):\n"
        "    k = params.get('k', 0)\n"
        "    return grid + k\n"
    )
    p = _make_solved_proposal(code, name_override="valid")
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is True
    # The updated content must parse
    ast.parse(result["new_content"])


def test_apply_proposal_registered_op_is_callable(tmp_path):
    """After apply, exec'ing the new file exposes the op in OPS and it
    produces correct output."""
    dsl = tmp_path / "dsl.py"
    dsl.write_text(_MINI_DSL)
    code = (
        "def _op_add_one(grid, params):\n"
        "    return grid + 1\n"
    )
    p = _make_solved_proposal(code, name_override="add_one")
    result = apply_proposal(p, dsl_path=str(dsl))
    assert result["applied"] is True

    # exec the new content, check OPS has the new key
    import numpy as np
    ns = {}
    exec(compile(result["new_content"], str(dsl), "exec"), ns)
    assert "add_one" in ns["OPS"]
    out = ns["OPS"]["add_one"](np.array([[1, 2]]), {})
    np.testing.assert_array_equal(out, [[2, 3]])
    # And dsl_apply dispatching by name also works
    result_grid = ns["dsl_apply"](
        [{"op": "add_one", "params": {}}], [[1, 2]])
    assert result_grid == [[2, 3]]


def test_apply_proposal_file_shape_error(tmp_path):
    """If dsl.py is missing the Dispatcher marker we fail loud."""
    dsl = tmp_path / "dsl.py"
    dsl.write_text("x = 1\n")
    code = "def _op_x(g, p):\n    return g"
    p = _make_solved_proposal(code, name_override="x")
    with pytest.raises(RuntimeError, match="Dispatcher"):
        apply_proposal(p, dsl_path=str(dsl))


# ---------- Iteration 2.5: search_space + apply_detector ----------


_MINI_LEARNER = (
    "from __future__ import annotations\n"
    "from typing import Any, Dict, List, Optional\n"
    "\n"
    "\n"
    "class LearnerAgent:\n"
    "    _AUTO_APPLIED_DETECTOR_NAMES = [\n"
    "        # AUTO-APPLIED-DETECTORS-START\n"
    "        # AUTO-APPLIED-DETECTORS-END\n"
    "    ]\n"
    "\n"
    "    def _candidate_from_program(self, program, test_input,\n"
    "                                 train_examples, source, extras=None):\n"
    "        # stub\n"
    "        return None\n"
    "\n"
    "    def _solve_seed_ray_fill_puzzle(self, test_input, train_examples):\n"
    "        return None\n"
    "\n"
    "    def _solve_composition_puzzle(self,\n"
    "                                   test_input,\n"
    "                                   train_examples):\n"
    "        inner_detectors = [\n"
    "            self._solve_seed_ray_fill_puzzle,\n"
    "            self._solve_tiling_puzzle,\n"
    "        ]\n"
    "        return None\n"
    "\n"
    "    def _solve_tiling_puzzle(self, test_input, train_examples):\n"
    "        return None\n"
)


def _make_solved_proposal_with_search(code, name_override,
                                        search_space):
    p = _make_solved_proposal(code, name_override=name_override)
    p.search_space = search_space
    return p


def test_generate_detector_code_produces_valid_python():
    import ast
    code = generate_detector_code(
        "my_op",
        search_space=[{"a": 1}, {"a": 2, "b": "x"}],
        rationale="test rationale",
        source_puzzle_id="p123",
    )
    # Must parse when wrapped in a class body
    wrapped = "class C:\n" + code
    ast.parse(wrapped)
    # Key fragments present
    assert "_MY_OP_SEARCH" in code
    assert 'def _solve_my_op_puzzle(' in code
    assert '"op": "my_op"' in code
    assert '"my_op_rule_executor"' in code
    assert "p123" in code   # source puzzle annotation


def test_generate_detector_code_empty_search_space():
    import ast
    code = generate_detector_code("empty_op", search_space=[])
    wrapped = "class C:\n" + code
    ast.parse(wrapped)
    assert "_EMPTY_OP_SEARCH" in code


# ---------- _trim_rationale_for_comment (item 5) ----------


def test_trim_rationale_short_passes_through():
    s = "Short rationale that fits."
    assert _trim_rationale_for_comment(s, limit=200) == s


def test_trim_rationale_collapses_newlines():
    s = "First sentence.\nSecond sentence."
    out = _trim_rationale_for_comment(s, limit=200)
    assert "\n" not in out
    assert out == "First sentence. Second sentence."


def test_trim_rationale_long_trims_to_sentence_boundary():
    # 300+ chars with multiple sentence endings; expect cut at the last
    # period within the 200-char budget, with a `…` suffix.
    s = (
        "Changed from finding only the first zero row to finding ALL zero "
        "rows. The original implementation missed multiple zero columns "
        "in pairs 2 and 3. Now it iterates through every column carefully "
        "and fills the entire grid."
    )
    out = _trim_rationale_for_comment(s, limit=200)
    assert len(out) <= 202  # +2 for " …" suffix
    # Must end with ellipsis token
    assert out.endswith("…")
    # The character before the ellipsis suffix should be sentence punctuation
    # (we appended " …" after the last `.` in the budget)
    assert out[:-2].rstrip().endswith(".")


def test_trim_rationale_no_sentence_punctuation_falls_back():
    # 250 chars, no `.`, `!`, or `?` at all.
    s = "x" * 250
    out = _trim_rationale_for_comment(s, limit=200)
    # Falls back to char truncation + ellipsis
    assert out.endswith("…")
    assert len(out) <= 201
    # Body is only x's
    assert set(out[:-1]) == {"x"}


def test_trim_rationale_handles_empty_input():
    assert _trim_rationale_for_comment("", limit=200) == "auto-generated detector"
    assert _trim_rationale_for_comment("   ", limit=200) == "auto-generated detector"


def test_trim_rationale_question_and_exclamation_count():
    s = (
        "Is the pattern symmetric? Yes! It mirrors top to bottom. "
        + ("padding " * 40)  # push past 200 chars
    )
    out = _trim_rationale_for_comment(s, limit=200)
    assert out.endswith("…")
    # Punctuation before " …" must be one of `.!?`
    body = out[:-2].rstrip()
    assert body[-1] in ".!?"


def test_generate_detector_code_uses_trimmed_rationale():
    """Long rationale should appear trimmed to a sentence in the comment."""
    long_rationale = (
        "Changed from finding only the first zero row/column to finding "
        "ALL zero rows and columns. The original implementation missed "
        "filling multiple zero columns in pairs 2 and 3. Now it iterates "
        "through all rows and columns to fill them properly."
    )
    code = generate_detector_code(
        "fill_zeros",
        search_space=[{"k": 1}],
        rationale=long_rationale,
        source_puzzle_id="abc123",
    )
    # The rationale comment should not end mid-word — the previous bug was
    # truncation at "iterates through all" with no terminator.
    rationale_line = next(
        (ln for ln in code.split("\n")
         if "Changed from" in ln and ln.lstrip().startswith("#")),
        None,
    )
    assert rationale_line is not None, code
    # Strip the leading "    # " prefix
    body = rationale_line.lstrip().lstrip("#").strip()
    # If trimmed (it will be, since input is >200 chars), must end with `…`
    if "…" in body:
        assert body.endswith("…")


def test_apply_detector_refuses_without_search_space(tmp_path):
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = _make_solved_proposal_with_search(
        "def _op_empty(g, params):\n    return g",
        "empty", search_space=[])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is False
    assert "search_space" in result["error"]
    # No file mutation
    assert learner.read_text() == _MINI_LEARNER


def test_apply_detector_refuses_unsolved(tmp_path):
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = PrimitiveProposal(
        puzzle_id="p", code="def _op_x(g, p):\n    return g",
        status="evaluated", train_matches=0, train_total=3,
        search_space=[{"k": 1}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is False
    assert "does not solve" in result["error"]


def test_apply_detector_refuses_on_collision(tmp_path):
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    # _solve_seed_ray_fill_puzzle already exists
    p = _make_solved_proposal_with_search(
        "def _op_seed_ray_fill(g, p):\n    return g",
        "seed_ray_fill", search_space=[{}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is False
    assert "collision" in result["error"]


def test_apply_detector_happy_path(tmp_path):
    import ast
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = _make_solved_proposal_with_search(
        "def _op_new_thing(g, params):\n    return g",
        "new_thing",
        search_space=[{"mode": "a"}, {"mode": "b"}],
    )
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    assert result["detector_name"] == "_solve_new_thing_puzzle"
    nc = result["new_content"]
    # Both the method and the inner_detectors registration present
    assert "def _solve_new_thing_puzzle(" in nc
    assert "self._solve_new_thing_puzzle," in nc
    # inner_detectors entry is after seed_ray_fill entry (appended)
    srf_idx = nc.find("self._solve_seed_ray_fill_puzzle,")
    new_idx = nc.find("self._solve_new_thing_puzzle,")
    assert srf_idx < new_idx
    # And new method is BEFORE _solve_composition_puzzle
    method_idx = nc.find("def _solve_new_thing_puzzle(")
    comp_idx = nc.find("def _solve_composition_puzzle(")
    assert method_idx < comp_idx
    # File is still valid Python
    ast.parse(nc)


def test_apply_detector_generated_method_is_executable(tmp_path):
    """Exec the new learner.py, instantiate the class, and verify the
    auto-generated detector method exists and can be called."""
    import numpy as np
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = _make_solved_proposal_with_search(
        "def _op_idp(g, params):\n    return g",
        "idp", search_space=[{"x": 1}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True

    ns: dict = {}
    exec(compile(result["new_content"], str(learner), "exec"), ns)
    agent = ns["LearnerAgent"]()
    # The new method exists and is callable
    assert hasattr(agent, "_solve_idp_puzzle")
    # Empty train_examples → None (short-circuit)
    assert agent._solve_idp_puzzle([[1]], []) is None


def test_apply_detector_file_shape_error(tmp_path):
    learner = tmp_path / "learner.py"
    learner.write_text("class LearnerAgent:\n    pass\n")  # no anchor
    p = _make_solved_proposal_with_search(
        "def _op_x(g, p):\n    return g", "x",
        search_space=[{}])
    with pytest.raises(RuntimeError, match="insertion anchor"):
        apply_detector(p, learner_path=str(learner))


def test_apply_detector_appends_to_auto_applied_list(tmp_path):
    """The new splice — Phase-0 depth-1 wiring. Without this the
    detector would only be reachable via composition search, which
    can't catch puzzles solved by the primitive alone (composition
    wraps each inner with a first_op)."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = _make_solved_proposal_with_search(
        "def _op_xyz(g, params):\n    return g",
        "xyz", search_space=[{"k": 1}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    nc = result["new_content"]
    # The method name lands inside the AUTO-APPLIED markers
    start = nc.find("# AUTO-APPLIED-DETECTORS-START")
    end = nc.find("# AUTO-APPLIED-DETECTORS-END")
    assert start != -1 and end != -1 and start < end
    region = nc[start:end]
    assert '"_solve_xyz_puzzle"' in region


def test_apply_detector_round_trip_populates_class_attr(tmp_path):
    """Exec the spliced file and confirm _AUTO_APPLIED_DETECTOR_NAMES
    contains the new method name. This is the contract solve_arc_iterative
    relies on — if the splice lands but the class attr stays empty, the
    Phase-0 loop iterates nothing."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    p = _make_solved_proposal_with_search(
        "def _op_my_thing(g, params):\n    return g",
        "my_thing", search_space=[{"a": 1}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True

    ns: dict = {}
    exec(compile(result["new_content"], str(learner), "exec"), ns)
    cls = ns["LearnerAgent"]
    assert "_solve_my_thing_puzzle" in cls._AUTO_APPLIED_DETECTOR_NAMES
    # And the method exists, so getattr() in the loop will resolve it
    assert hasattr(cls(), "_solve_my_thing_puzzle")


def test_apply_detector_two_proposals_both_appear_in_auto_list(tmp_path):
    """Sequential apply_detector calls both register — the splice
    inserts above the END marker, so the second call doesn't overwrite
    the first."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)

    p1 = _make_solved_proposal_with_search(
        "def _op_first(g, params):\n    return g",
        "first", search_space=[{}])
    r1 = apply_detector(p1, learner_path=str(learner))
    assert r1["applied"] is True
    learner.write_text(r1["new_content"])

    p2 = _make_solved_proposal_with_search(
        "def _op_second(g, params):\n    return g",
        "second", search_space=[{}])
    r2 = apply_detector(p2, learner_path=str(learner))
    assert r2["applied"] is True

    nc = r2["new_content"]
    start = nc.find("# AUTO-APPLIED-DETECTORS-START")
    end = nc.find("# AUTO-APPLIED-DETECTORS-END")
    region = nc[start:end]
    assert '"_solve_first_puzzle"' in region
    assert '"_solve_second_puzzle"' in region
    # Order: first appended before second
    assert region.find('"_solve_first_puzzle"') < region.find(
        '"_solve_second_puzzle"')


def test_apply_detector_fails_loud_on_missing_auto_anchor(tmp_path):
    """If the AUTO-APPLIED-DETECTORS-END marker is missing, splice
    fails loud rather than silently skipping the Phase-0 wiring."""
    # Strip the marker block from the fixture
    bad_fixture = _MINI_LEARNER.replace(
        "    _AUTO_APPLIED_DETECTOR_NAMES = [\n"
        "        # AUTO-APPLIED-DETECTORS-START\n"
        "        # AUTO-APPLIED-DETECTORS-END\n"
        "    ]\n"
        "\n", "")
    learner = tmp_path / "learner.py"
    learner.write_text(bad_fixture)
    p = _make_solved_proposal_with_search(
        "def _op_zzz(g, params):\n    return g",
        "zzz", search_space=[{}])
    with pytest.raises(RuntimeError, match="auto-applied end anchor"):
        apply_detector(p, learner_path=str(learner))


def test_apply_detector_survives_complex_search_space(tmp_path):
    """Nested dicts + lists + mixed types should round-trip via
    json.dumps in generate_detector_code."""
    import ast
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    search = [
        {"axis": 0, "colors": [1, 2, 3], "mode": "strict"},
        {"axis": 1, "colors": [], "mode": "loose", "threshold": 0.5},
        {},  # truly-parameterless fallback
    ]
    p = _make_solved_proposal_with_search(
        "def _op_complex(g, params):\n    return g", "complex",
        search_space=search)
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    ast.parse(result["new_content"])


# ---------- params-unused dead-search-space prune ----------


def test_op_params_used_detects_subscript_access():
    code = ("def _op_foo(grid, params):\n"
            "    color = params['color']\n"
            "    return grid * 0 + color\n")
    assert _op_params_used(code, "foo") is True


def test_op_params_used_detects_get_access():
    code = ("def _op_foo(grid, params):\n"
            "    return grid * 0 + params.get('c', 1)\n")
    assert _op_params_used(code, "foo") is True


def test_op_params_used_detects_double_star_unpack():
    code = ("def _op_foo(grid, params):\n"
            "    helper = dict(default=1, **params)\n"
            "    return grid\n")
    assert _op_params_used(code, "foo") is True


def test_op_params_used_returns_false_when_unused():
    # The exact shape of #465's auto-applied primitive: takes params,
    # never reads it.
    code = ("def _op_foo(grid, params):\n"
            "    output = grid * 0\n"
            "    output[grid != 0] = 1\n"
            "    return output\n")
    assert _op_params_used(code, "foo") is False


def test_op_params_used_ignores_nested_function_params():
    # An inner function with its own `params` arg shouldn't fool the
    # walker into thinking the outer function reads params.
    code = ("def _op_foo(grid, params):\n"
            "    def helper(params):\n"
            "        return params['x']\n"
            "    return grid\n")
    assert _op_params_used(code, "foo") is False


def test_op_params_used_ignores_lambda_params():
    code = ("def _op_foo(grid, params):\n"
            "    f = lambda params: params + 1\n"
            "    return grid\n")
    assert _op_params_used(code, "foo") is False


def test_op_params_used_handles_unparseable_code():
    # Conservative: if we can't parse, assume params IS used so we
    # don't accidentally prune a real search space.
    assert _op_params_used("def _op_x(grid, params:\n  return grid", "x") is True


def test_op_params_used_handles_missing_function():
    assert _op_params_used("x = 1\n", "foo") is True


def test_apply_detector_collapses_search_space_when_params_unused(tmp_path):
    """The point of the prune: if the op never reads params, the 8
    search-space entries all hit the same code path. Collapse to [{}]
    so Phase-0 doesn't dispatch the same call 8 times."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    # Code identical in shape to PR #465's auto-applied op.
    code = ("def _op_blocks(grid, params):\n"
            "    output = grid * 0\n"
            "    return output\n")
    p = _make_solved_proposal_with_search(
        code, "blocks",
        search_space=[
            {}, {"radius": 2}, {"block_color": 1}, {"block_color": 2},
            {"marker_color": 5}, {"marker_color": 3},
            {"radius": 1}, {"radius": 3},
        ])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    nc = result["new_content"]
    # The detector's literal search list should now be just one empty
    # dict, not the original 8.
    search_marker = "_BLOCKS_SEARCH"
    assert search_marker in nc
    block_start = nc.find(search_marker)
    block_end = nc.find("]", block_start)
    block = nc[block_start:block_end + 1]
    # Single empty-dict entry means {} appears once, no other params.
    assert block.count("{}") == 1
    assert "radius" not in block
    assert "block_color" not in block
    assert "marker_color" not in block
    # And the proposal object itself is unchanged — we only mutated
    # the codegen input, not the persisted proposal.
    assert len(p.search_space) == 8


def test_apply_detector_preserves_search_space_when_params_used(tmp_path):
    """Counter-example: when the op DOES read params, the full search
    space is rendered — we must not over-prune."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    code = ("def _op_uses(grid, params):\n"
            "    return grid + params.get('shift', 0)\n")
    p = _make_solved_proposal_with_search(
        code, "uses",
        search_space=[{"shift": 1}, {"shift": 2}, {"shift": 3}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    nc = result["new_content"]
    # All three entries survive
    assert nc.count('"shift"') == 3


def test_apply_detector_does_not_collapse_singleton(tmp_path):
    """If the search space already has only one entry, leave it alone
    even if params is unused — there's nothing to prune."""
    learner = tmp_path / "learner.py"
    learner.write_text(_MINI_LEARNER)
    code = ("def _op_only(grid, params):\n"
            "    return grid * 0\n")
    p = _make_solved_proposal_with_search(
        code, "only", search_space=[{"only_entry": True}])
    result = apply_detector(p, learner_path=str(learner))
    assert result["applied"] is True
    # The original singleton entry survives
    assert '"only_entry": true' in result["new_content"]


# ---------- JSON parse picks up search_space ----------


def test_propose_primitive_parses_search_space():
    proposal_json = json.dumps({
        "name": "foo",
        "rationale": "test",
        "code": "def _op_foo(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
        "search_space": [{}, {"k": 1}, {"k": 2}],
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],
    }, max_retries=0)
    assert result.solves_training
    assert result.search_space == [{}, {"k": 1}, {"k": 2}]


def test_propose_primitive_filters_bad_search_space():
    proposal_json = json.dumps({
        "name": "foo",
        "rationale": "test",
        "code": "def _op_foo(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
        "search_space": [{"good": 1}, "not a dict", 42, {"also_good": 2}],
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],
    }, max_retries=0)
    # Only the two dicts survive; strings and ints filtered
    assert result.search_space == [{"good": 1}, {"also_good": 2}]


def test_propose_primitive_missing_search_space_is_empty():
    proposal_json = json.dumps({
        "name": "foo",
        "rationale": "test",
        "code": "def _op_foo(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
        # No search_space key at all
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],
    }, max_retries=0)
    assert result.search_space == []


def test_max_retries_zero_means_no_retry():
    partial = json.dumps({
        "name": "id", "rationale": "",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    good = json.dumps({
        "name": "flip", "rationale": "",
        "code": "def _op_flip(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    llm = _sequential_llm([partial, good])
    ext = LearnerExtender(llm)
    result = ext.propose_primitive({
        "puzzle_id": "p",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],  # flip needed
    }, max_retries=0)
    assert not result.solves_training
    assert result.n_attempts == 1
    assert llm.invoke.call_count == 1



# ---------- Cell-level diff feedback (retry-tuning) ----------


def test_format_pair_diff_no_diffs_returns_marker():
    expected = [[1, 2], [3, 4]]
    got = [[1, 2], [3, 4]]
    out = _format_pair_diff(expected, got)
    assert "no cell-level diff" in out


def test_format_pair_diff_lists_mismatches():
    expected = [[1, 2], [3, 4]]
    got = [[1, 9, ], [3, 4]]
    out = _format_pair_diff(expected, got)
    # Header + one diff line; format `(r, c): ev → gv`
    assert "got != expected" in out
    assert "(0, 1): 2 → 9" in out


def test_format_pair_diff_caps_at_max_diffs_with_summary():
    # 5x5 entirely-different output; cap to 3 visible diffs
    expected = [[0] * 5 for _ in range(5)]
    got = [[1] * 5 for _ in range(5)]
    out = _format_pair_diff(expected, got, max_diffs=3)
    # First 3 listed
    assert "(0, 0): 0 → 1" in out
    assert "(0, 1): 0 → 1" in out
    assert "(0, 2): 0 → 1" in out
    # Truncation summary mentions the remaining count (25 total - 3 = 22)
    assert "and 22 more" in out


def test_format_pair_diff_handles_shape_mismatch():
    expected = [[1, 2], [3, 4]]
    got = [[1, 2, 3]]
    out = _format_pair_diff(expected, got)
    assert "shape mismatch" in out
    assert "2×2" in out and "1×3" in out


def test_format_pair_diff_handles_none_got():
    out = _format_pair_diff([[1, 2]], None)
    assert "no output" in out


def test_format_per_pair_feedback_includes_diff_for_missed_pair_only():
    # Pair 1 matched, pair 2 missed
    train_pairs = [
        {"input": [[0]], "output": [[1]]},
        {"input": [[0]], "output": [[2]]},
    ]
    per_pair = [
        {"matched": True, "output": [[1]]},
        {"matched": False, "output": [[5]]},
    ]
    fb = _format_per_pair_feedback(train_pairs, per_pair)
    # Pair 1 (matched) should NOT have a Diff section
    assert "MATCHED" in fb and "MISSED" in fb
    pair1, pair2 = fb.split("Pair 2 [MISSED]")
    assert "Diff" not in pair1
    # Pair 2 (missed) gets the diff
    assert "Diff (cells where got != expected):" in pair2
    assert "(0, 0): 2 → 5" in pair2


def test_format_per_pair_feedback_handles_runtime_error_pair():
    # Pair raised at runtime — no `output`, just `error`. Should include
    # the error line and skip the diff (no got to diff against).
    train_pairs = [{"input": [[0]], "output": [[1]]}]
    per_pair = [{"matched": False, "error": "ValueError: boom"}]
    fb = _format_per_pair_feedback(train_pairs, per_pair)
    assert "Error:    ValueError: boom" in fb
    assert "Diff" not in fb


# ---------- max_retries default is 4 (was 2 pre-tuning) ----------


def test_propose_primitive_default_max_retries_is_four():
    """Pin the new default budget — 5 total attempts (1 initial + 4
    retries). The 2026-04-30 verification batch had partial-match
    proposals that stagnated at the previous max_retries=2 cap."""
    import inspect
    sig = inspect.signature(LearnerExtender.propose_primitive)
    assert sig.parameters["max_retries"].default == 4


# ---------- Cross-batch outcome persistence ----------


def _make_proposal(*, status="evaluated", matches=2, total=3, name="op_x",
                   puzzle_id="p_test", code="def _op_x(g, p): return g",
                   attempts=1, elapsed=1.0, search_space=None):
    p = PrimitiveProposal(puzzle_id=puzzle_id)
    p.status = status
    p.train_matches = matches
    p.train_total = total
    p.name = name
    p.n_attempts = attempts
    p.elapsed_s = elapsed
    p.code = code
    p.search_space = search_space if search_space is not None else [{"k": 1}]
    p.params_for_puzzle = {}
    p.rationale = "test rationale"
    p.error = ""
    return p


def test_classify_outcome_full():
    from src.agents.learner_extender import _classify_outcome
    p = _make_proposal(status="evaluated", matches=3, total=3)
    assert _classify_outcome(p) == "full"


def test_classify_outcome_partial():
    from src.agents.learner_extender import _classify_outcome
    p = _make_proposal(status="evaluated", matches=1, total=3)
    assert _classify_outcome(p) == "partial"


def test_classify_outcome_zero():
    from src.agents.learner_extender import _classify_outcome
    p = _make_proposal(status="evaluated", matches=0, total=3)
    assert _classify_outcome(p) == "zero"


def test_classify_outcome_banned():
    from src.agents.learner_extender import _classify_outcome
    p = _make_proposal(status="banned_code", matches=0, total=0)
    assert _classify_outcome(p) == "banned"


def test_classify_outcome_parse_and_exec_errors():
    from src.agents.learner_extender import _classify_outcome
    p1 = _make_proposal(status="parse_error", matches=0, total=0)
    p2 = _make_proposal(status="exec_error", matches=0, total=0)
    assert _classify_outcome(p1) == "parse_error"
    assert _classify_outcome(p2) == "exec_error"


def test_classify_outcome_other_for_unknown_status():
    from src.agents.learner_extender import _classify_outcome
    p = _make_proposal(status="llm_error", matches=0, total=0)
    assert _classify_outcome(p) == "other"


def test_record_proposal_outcome_writes_jsonl(tmp_path):
    from src.agents.learner_extender import record_proposal_outcome
    log = tmp_path / "extender.jsonl"
    p = _make_proposal()
    written = record_proposal_outcome(p, log_path=log)
    assert written.exists()
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["puzzle_id"] == "p_test"
    assert rec["name"] == "op_x"
    assert rec["outcome_class"] == "partial"
    assert rec["status"] == "evaluated"
    assert rec["train_matches"] == 2
    assert rec["train_total"] == 3
    assert "timestamp" in rec
    assert rec["timestamp"].endswith("Z")


def test_record_proposal_outcome_appends_not_overwrites(tmp_path):
    from src.agents.learner_extender import record_proposal_outcome
    log = tmp_path / "extender.jsonl"
    record_proposal_outcome(_make_proposal(name="first"), log_path=log)
    record_proposal_outcome(_make_proposal(name="second"), log_path=log)
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["name"] == "first"
    assert json.loads(lines[1])["name"] == "second"


def test_record_proposal_outcome_creates_parent_dir(tmp_path):
    from src.agents.learner_extender import record_proposal_outcome
    log = tmp_path / "nested" / "deeper" / "extender.jsonl"
    record_proposal_outcome(_make_proposal(), log_path=log)
    assert log.exists()


def test_record_proposal_outcome_puzzle_id_override(tmp_path):
    """Caller-supplied puzzle_id wins over proposal.puzzle_id."""
    from src.agents.learner_extender import record_proposal_outcome
    log = tmp_path / "extender.jsonl"
    record_proposal_outcome(
        _make_proposal(puzzle_id="from_proposal"),
        puzzle_id="from_caller",
        log_path=log)
    rec = json.loads(log.read_text().strip())
    assert rec["puzzle_id"] == "from_caller"


def test_record_proposal_outcome_includes_full_code_and_search_space(
        tmp_path):
    """The persisted record must include enough to re-prompt or
    re-evaluate the proposal in a future session."""
    from src.agents.learner_extender import record_proposal_outcome
    log = tmp_path / "extender.jsonl"
    p = _make_proposal(
        code="def _op_x(g, p):\n    return g.copy()",
        search_space=[{"a": 1}, {"a": 2}, {"a": 3}],
    )
    record_proposal_outcome(p, log_path=log)
    rec = json.loads(log.read_text().strip())
    assert "g.copy()" in rec["code"]
    assert rec["search_space"] == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_read_proposal_outcomes_empty_when_no_log(tmp_path):
    from src.agents.learner_extender import read_proposal_outcomes
    out = read_proposal_outcomes(log_path=tmp_path / "missing.jsonl")
    assert out == []


def test_read_proposal_outcomes_filters_by_puzzle_id(tmp_path):
    from src.agents.learner_extender import (
        record_proposal_outcome, read_proposal_outcomes,
    )
    log = tmp_path / "extender.jsonl"
    record_proposal_outcome(_make_proposal(puzzle_id="A"), log_path=log)
    record_proposal_outcome(_make_proposal(puzzle_id="B"), log_path=log)
    record_proposal_outcome(_make_proposal(puzzle_id="A"), log_path=log)
    a_only = read_proposal_outcomes(log_path=log, puzzle_id="A")
    assert len(a_only) == 2
    assert all(r["puzzle_id"] == "A" for r in a_only)


def test_read_proposal_outcomes_filters_by_outcome_class(tmp_path):
    from src.agents.learner_extender import (
        record_proposal_outcome, read_proposal_outcomes,
    )
    log = tmp_path / "extender.jsonl"
    record_proposal_outcome(
        _make_proposal(status="evaluated", matches=3, total=3), log_path=log)
    record_proposal_outcome(
        _make_proposal(status="evaluated", matches=1, total=3), log_path=log)
    record_proposal_outcome(
        _make_proposal(status="banned_code", matches=0, total=0),
        log_path=log)
    partials = read_proposal_outcomes(
        log_path=log, outcome_class="partial")
    assert len(partials) == 1
    assert partials[0]["outcome_class"] == "partial"


def test_read_proposal_outcomes_skips_corrupted_lines(tmp_path):
    """A corrupted JSON line shouldn't fail the whole read — readers
    should be resilient to a partial write or manual edit."""
    from src.agents.learner_extender import read_proposal_outcomes
    log = tmp_path / "extender.jsonl"
    log.write_text(
        '{"puzzle_id": "valid", "outcome_class": "full"}\n'
        '{not valid json\n'
        '{"puzzle_id": "also_valid", "outcome_class": "zero"}\n'
    )
    out = read_proposal_outcomes(log_path=log)
    assert len(out) == 2
    assert {r["puzzle_id"] for r in out} == {"valid", "also_valid"}


# ---------- Warm-start prompts (PRIOR ATTEMPTS block) ----------


def _rec(*, name="op_x", matches=1, total=3, outcome_class="partial",
         n_attempts=3, code="def _op_x(g, p):\n    return g",
         timestamp="2026-04-30T10:00:00Z"):
    return {
        "name": name, "train_matches": matches, "train_total": total,
        "outcome_class": outcome_class, "n_attempts": n_attempts,
        "code": code, "timestamp": timestamp,
    }


def test_format_prior_attempts_empty_returns_empty_string():
    """Cold-start callers (no prior log entries) must see no prompt
    change. _format_prior_attempts returning '' is what _build_prompt
    short-circuits on."""
    assert _format_prior_attempts([]) == ""


def test_format_prior_attempts_includes_partial_code():
    out = _format_prior_attempts([_rec(matches=2, total=3)])
    assert "PRIOR ATTEMPTS" in out
    assert "op_x" in out
    assert "(2/3" in out
    # Partial-match record's code is included
    assert "def _op_x" in out


def test_format_prior_attempts_omits_zero_match_code():
    """For zero-match records we show the summary line but NOT the
    full code — the LLM doesn't need the wrong-from-the-start code,
    just the signal that this name/approach has been tried."""
    rec = _rec(matches=0, total=4, outcome_class="zero",
               code="def _op_x(g, p):\n    return g[::-1]")
    out = _format_prior_attempts([rec])
    assert "op_x" in out
    assert "(0/4" in out
    assert "def _op_x" not in out, (
        "zero-match code should NOT be included — only the summary")


def test_format_prior_attempts_caps_records_most_recent_first():
    # 5 records, oldest first (matching JSONL append order)
    recs = [_rec(name=f"v{i}", timestamp=f"2026-04-30T0{i}:00:00Z")
            for i in range(5)]
    out = _format_prior_attempts(recs, max_records=2)
    # Most recent (v4) appears
    assert "v4" in out
    # Second-most-recent (v3) appears
    assert "v3" in out
    # Older entries don't
    assert "v0" not in out
    assert "v1" not in out
    # Order: v4 before v3 in the rendered text
    assert out.index("v4") < out.index("v3")


def test_format_prior_attempts_truncates_long_code():
    long_code = "\n".join(f"    line_{i}" for i in range(60))
    out = _format_prior_attempts(
        [_rec(matches=1, total=3, code=long_code)],
        max_code_lines=10)
    # Truncation marker present
    assert "more lines" in out
    # Earlier lines shown
    assert "line_0" in out
    assert "line_9" in out
    # Later lines NOT shown
    assert "line_50" not in out


def test_build_prompt_cold_start_unchanged_when_no_log(tmp_path,
                                                        monkeypatch):
    """Critical contract: a fresh repo (no log file) gets exactly the
    cold-start prompt. PR #454 didn't change first-batch behavior;
    this PR mustn't either."""
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG",
        tmp_path / "missing.jsonl")
    extender = LearnerExtender(llm=MagicMock())
    entry = {
        "puzzle_id": "test_pid",
        "train_pairs": [{"input": [[1]], "output": [[2]]}],
        "rule_description": "swap",
        "mechanical": {"any_shape_change": False, "avg_size_ratio": 1.0,
                        "max_new_colors": 1},
    }
    prompt = extender._build_prompt(entry)
    assert "PRIOR ATTEMPTS" not in prompt
    # Cold-start template content is present
    assert "DSL primitive proposer" in prompt


def test_build_prompt_warm_start_injects_block_when_priors_exist(
        tmp_path, monkeypatch):
    """When the log has prior partial-match records for THIS puzzle,
    the prompt gains a PRIOR ATTEMPTS section."""
    log = tmp_path / "extender.jsonl"
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)

    from src.agents.learner_extender import record_proposal_outcome
    p = _make_proposal(
        puzzle_id="test_pid", name="prev_attempt",
        matches=1, total=3,
        code="def _op_prev(g, p):\n    return g.copy()")
    record_proposal_outcome(p, log_path=log)

    extender = LearnerExtender(llm=MagicMock())
    entry = {
        "puzzle_id": "test_pid",
        "train_pairs": [{"input": [[1]], "output": [[2]]}],
        "rule_description": "swap",
        "mechanical": {"any_shape_change": False, "avg_size_ratio": 1.0,
                        "max_new_colors": 1},
    }
    prompt = extender._build_prompt(entry)
    assert "PRIOR ATTEMPTS" in prompt
    assert "prev_attempt" in prompt
    assert "g.copy()" in prompt   # partial-match code is included
    # Cold-start content still present (warm-start AUGMENTS, doesn't replace)
    assert "DSL primitive proposer" in prompt


def test_build_prompt_warm_start_filters_to_this_puzzle(
        tmp_path, monkeypatch):
    """Prior attempts on OTHER puzzles must NOT leak into this one's
    prompt — each puzzle's history is independent."""
    log = tmp_path / "extender.jsonl"
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)

    from src.agents.learner_extender import record_proposal_outcome
    record_proposal_outcome(
        _make_proposal(puzzle_id="OTHER", name="leak_attempt",
                        matches=1, total=3),
        log_path=log)

    extender = LearnerExtender(llm=MagicMock())
    entry = {
        "puzzle_id": "TARGET",
        "train_pairs": [{"input": [[1]], "output": [[2]]}],
        "rule_description": "x",
        "mechanical": {"any_shape_change": False, "avg_size_ratio": 1.0,
                        "max_new_colors": 0},
    }
    prompt = extender._build_prompt(entry)
    assert "leak_attempt" not in prompt
    assert "PRIOR ATTEMPTS" not in prompt   # no prior records for TARGET


def test_build_prompt_warm_start_handles_log_read_failure(
        tmp_path, monkeypatch):
    """If reading the log raises (corruption, permissions, ...), the
    prompt builder falls back to cold-start. The whole PR's reason
    for existing is to help — failing closed defeats the purpose."""
    extender = LearnerExtender(llm=MagicMock())
    entry = {
        "puzzle_id": "test_pid",
        "train_pairs": [{"input": [[1]], "output": [[2]]}],
        "rule_description": "x",
        "mechanical": {"any_shape_change": False, "avg_size_ratio": 1.0,
                        "max_new_colors": 0},
    }
    with patch(
            "src.agents.learner_extender.read_proposal_outcomes",
            side_effect=OSError("permissions")):
        prompt = extender._build_prompt(entry)
    assert "PRIOR ATTEMPTS" not in prompt
    assert "DSL primitive proposer" in prompt   # cold-start still works


# ---------- Proposal exec watchdog (wedge prevention) ----------
# 2026-05-01 wedge: a scale-100 batch ran 92% CPU for 4+ hours stuck
# on one puzzle, most likely from an LLM-proposed primitive with an
# infinite loop. _evaluate_code now wraps each fn() call with a
# SIGALRM-based timeout so a runaway proposal aborts cleanly instead
# of hanging the batch.


def test_proposal_exec_timeout_passes_through_when_fast():
    """The context manager is a no-op for code that finishes promptly."""
    import time
    t0 = time.time()
    with _proposal_exec_timeout(10):
        x = 1 + 1
    assert time.time() - t0 < 1
    assert x == 2


def test_proposal_exec_timeout_raises_on_overrun():
    import time
    t0 = time.time()
    with pytest.raises(_ProposalTimeoutError):
        with _proposal_exec_timeout(1):
            while True:
                pass
    elapsed = time.time() - t0
    # Timer fired in roughly 1s — generous upper bound for jitter
    assert 0.5 < elapsed < 3.0, (
        f"watchdog should have fired around 1s; took {elapsed:.1f}s")


def test_proposal_exec_timeout_zero_seconds_is_disabled():
    """Passing seconds<=0 disables the watchdog (escape hatch for
    diagnostic runs that want to wait the LLM out)."""
    with _proposal_exec_timeout(0):
        pass   # must not raise even without a timer


def test_proposal_exec_timeout_restores_signal_handler():
    """After the context manager exits, the prior SIGALRM handler must
    be restored. Critical for nested timeout scenarios."""
    import signal
    if not hasattr(signal, "SIGALRM"):
        pytest.skip("SIGALRM unavailable")
    before = signal.getsignal(signal.SIGALRM)
    with _proposal_exec_timeout(5):
        # Inside the CM, our handler is installed
        assert signal.getsignal(signal.SIGALRM) is not before
    # On exit it goes back to whatever it was
    assert signal.getsignal(signal.SIGALRM) is before


def test_evaluate_code_aborts_infinite_loop_proposal():
    """End-to-end: a proposal with `while True:` no longer hangs the
    extender. The wedge prevention's load-bearing test."""
    import time
    code = (
        "def _op_runaway(grid, params):\n"
        "    while True:\n"
        "        pass\n"
        "    return grid\n"
    )
    train = [_pair([[0]], [[0]])]
    t0 = time.time()
    status, err, matches, total, name, per_pair = _evaluate_code(
        code, {}, train)
    elapsed = time.time() - t0
    # 10s default + a little overhead; must NOT take 30s+
    assert elapsed < 15, f"watchdog should have fired at ~10s; took {elapsed:.1f}s"
    assert status == "evaluated"   # the call itself completes
    assert matches == 0
    assert per_pair[0]["matched"] is False
    assert "_ProposalTimeoutError" in per_pair[0]["error"]


def test_evaluate_code_skips_remaining_pairs_after_timeout():
    """If the proposal looped on pair 1, don't waste time running it
    on pair 2 — it's almost certainly going to loop there too. Skip
    remaining pairs with a clear marker."""
    import time
    code = (
        "def _op_runaway(grid, params):\n"
        "    while True:\n"
        "        pass\n"
    )
    train = [_pair([[0]], [[0]]), _pair([[1]], [[1]]),
             _pair([[2]], [[2]])]
    t0 = time.time()
    status, err, matches, total, name, per_pair = _evaluate_code(
        code, {}, train)
    elapsed = time.time() - t0
    # Even with 3 pairs, total time should be ~10s (one timeout) not
    # ~30s (a timeout per pair).
    assert elapsed < 15, (
        f"only one pair should have hit the watchdog; took {elapsed:.1f}s")
    assert total == 3
    assert per_pair[0]["error"].startswith("_ProposalTimeoutError")
    assert "skipped" in per_pair[1]["error"]
    assert "skipped" in per_pair[2]["error"]


def test_evaluate_code_normal_proposals_unaffected():
    """Fast proposals run unchanged through the timeout wrapper."""
    code = (
        "def _op_identity(grid, params):\n"
        "    return grid\n"
    )
    train = [_pair([[1, 2]], [[1, 2]])]
    status, err, m, t, name, per_pair = _evaluate_code(code, {}, train)
    assert status == "evaluated"
    assert m == 1


def test_run_on_test_returns_false_on_timeout():
    """Held-out test runner has the same watchdog. On timeout it
    classifies the proposal as test-incorrect rather than test-correct."""
    code = (
        "def _op_runaway(grid, params):\n"
        "    while True:\n"
        "        pass\n"
    )
    import time
    t0 = time.time()
    result = _run_on_test(code, {}, [[0]], [[0]])
    elapsed = time.time() - t0
    assert elapsed < 15
    assert result is False


# ---------- Stagnation detection ----------


def _stag_record(outcome_class="partial", matches=1, total=3, name="op"):
    """Build a minimal persistence-log record dict for stagnation tests."""
    return {
        "outcome_class": outcome_class,
        "train_matches": matches,
        "train_total": total,
        "name": name,
        "n_attempts": 5,
        "code": "def _op_op(g, p): return g",
        "puzzle_id": "puzX",
        "timestamp": "2026-05-01T00:00:00Z",
    }


def test_detect_stagnation_returns_none_when_fewer_than_threshold():
    records = [_stag_record(), _stag_record()]
    assert _detect_stagnation(records, threshold=3) is None


def test_detect_stagnation_returns_signature_when_all_match():
    records = [_stag_record(), _stag_record(), _stag_record()]
    out = _detect_stagnation(records, threshold=3)
    assert out is not None
    assert out["count"] == 3
    assert out["signature"] == ("partial", 1, 3)


def test_detect_stagnation_returns_none_when_signatures_differ():
    records = [
        _stag_record(matches=1),
        _stag_record(matches=2),
        _stag_record(matches=1),
    ]
    assert _detect_stagnation(records, threshold=3) is None


def test_detect_stagnation_uses_only_recent_records():
    """Older non-matching records don't break stagnation if recent N match."""
    records = [
        _stag_record(matches=2),  # old, different — ignored
        _stag_record(matches=1),
        _stag_record(matches=1),
        _stag_record(matches=1),
    ]
    out = _detect_stagnation(records, threshold=3)
    assert out is not None
    assert out["signature"] == ("partial", 1, 3)


def test_detect_stagnation_disabled_when_threshold_zero_or_negative():
    records = [_stag_record(), _stag_record(), _stag_record()]
    assert _detect_stagnation(records, threshold=0) is None
    assert _detect_stagnation(records, threshold=-1) is None


def test_detect_stagnation_treats_full_outcome_as_not_stagnated():
    """Defensive: a 'full' outcome means a prior batch should have
    landed it. Don't skip, even if N records all show full."""
    records = [
        _stag_record(outcome_class="full", matches=3, total=3),
        _stag_record(outcome_class="full", matches=3, total=3),
        _stag_record(outcome_class="full", matches=3, total=3),
    ]
    assert _detect_stagnation(records, threshold=3) is None


def test_resolve_stagnation_threshold_explicit_overrides_env(monkeypatch):
    monkeypatch.setenv("FOCI_EXTENDER_STAGNATION_THRESHOLD", "7")
    assert _resolve_stagnation_threshold(2) == 2


def test_resolve_stagnation_threshold_uses_env_when_no_arg(monkeypatch):
    monkeypatch.setenv("FOCI_EXTENDER_STAGNATION_THRESHOLD", "5")
    assert _resolve_stagnation_threshold(None) == 5


def test_resolve_stagnation_threshold_falls_back_on_bad_env(monkeypatch):
    monkeypatch.setenv("FOCI_EXTENDER_STAGNATION_THRESHOLD", "not-a-number")
    # Falls back to default (3); the test is robust to default-bumps via
    # importing the constant.
    from src.agents.learner_extender import _DEFAULT_STAGNATION_THRESHOLD
    assert _resolve_stagnation_threshold(None) == _DEFAULT_STAGNATION_THRESHOLD


def test_resolve_stagnation_threshold_default_when_unset(monkeypatch):
    monkeypatch.delenv("FOCI_EXTENDER_STAGNATION_THRESHOLD", raising=False)
    from src.agents.learner_extender import _DEFAULT_STAGNATION_THRESHOLD
    assert _resolve_stagnation_threshold(None) == _DEFAULT_STAGNATION_THRESHOLD


def _seed_log_with_stagnated_records(tmp_path, puzzle_id, n=3,
                                      matches=1, total=3,
                                      outcome_class="partial"):
    """Write `n` identical-signature records to the persistence log
    and return the path. Identical signature = same triple of
    (outcome_class, train_matches, train_total)."""
    log = tmp_path / "extender_proposals.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for i in range(n):
            rec = {
                "timestamp": f"2026-05-01T00:00:0{i}Z",
                "puzzle_id": puzzle_id,
                "name": f"op_v{i}",
                "outcome_class": outcome_class,
                "status": "evaluated",
                "train_matches": matches,
                "train_total": total,
                "n_attempts": 5,
                "elapsed_s": 30.0,
                "code": "def _op_x(g, p): return g",
                "params_for_puzzle": {},
                "search_space": [],
                "rationale": "",
                "error": "",
                "batch_tag": "tagged",
            }
            f.write(json.dumps(rec) + "\n")
    return log


def test_propose_primitive_skips_stagnated_puzzle(tmp_path, monkeypatch):
    """Seed log with 3 identical-signature partial records; propose
    must short-circuit to status='stagnated' WITHOUT invoking the LLM."""
    log = _seed_log_with_stagnated_records(tmp_path, puzzle_id="stuck01")
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)

    llm = MagicMock()
    ext = LearnerExtender(llm)
    result = ext.propose_primitive({
        "puzzle_id": "stuck01",
        "train_pairs": [
            _pair([[1, 2]], [[2, 1]]),
            _pair([[3, 4]], [[4, 3]]),
        ],
    })
    assert result.status == "stagnated"
    assert result.solves_training is False
    assert "stalled" in result.error or "converged" in result.error
    # Crucially, the LLM was NOT consulted.
    llm.invoke.assert_not_called()
    # And the stagnated stub carries forward the cohort's matches/total
    # so downstream readers see the ceiling.
    assert result.train_matches == 1
    assert result.train_total == 3
    assert result.n_attempts == 0


def test_propose_primitive_runs_when_signatures_differ(tmp_path, monkeypatch):
    """3 records with DIFFERENT signatures → no stagnation; LLM runs."""
    log = tmp_path / "extender_proposals.jsonl"
    with log.open("w", encoding="utf-8") as f:
        for matches in (0, 1, 2):
            f.write(json.dumps({
                "timestamp": f"2026-05-01T00:00:0{matches}Z",
                "puzzle_id": "exploring", "name": "op",
                "outcome_class": "partial",
                "status": "evaluated",
                "train_matches": matches, "train_total": 3,
                "n_attempts": 5, "elapsed_s": 30.0,
                "code": "def _op_op(g, p): return g",
                "params_for_puzzle": {}, "search_space": [],
                "rationale": "", "error": "", "batch_tag": "x",
            }) + "\n")
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)

    proposal_json = json.dumps({
        "name": "flip", "rationale": "flip",
        "code": "def _op_flip(grid, params):\n    return np.fliplr(grid)",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "exploring",
        "train_pairs": [_pair([[1, 2]], [[2, 1]])],
    })
    assert result.status != "stagnated"
    # LLM was actually called.
    assert ext.llm.invoke.call_count >= 1


def test_propose_primitive_runs_with_fewer_than_threshold_records(
        tmp_path, monkeypatch):
    """1 record (< default threshold of 3) → cold-start; LLM runs."""
    log = _seed_log_with_stagnated_records(tmp_path, "fresh01", n=1)
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
    proposal_json = json.dumps({
        "name": "id", "rationale": "id",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "fresh01",
        "train_pairs": [_pair([[1]], [[1]])],
    })
    assert result.status != "stagnated"
    assert ext.llm.invoke.call_count >= 1


def test_propose_primitive_stagnation_threshold_kwarg_overrides(
        tmp_path, monkeypatch):
    """Pass threshold=2 via kwarg; 2 identical records now trigger skip."""
    log = _seed_log_with_stagnated_records(tmp_path, "tunable01", n=2)
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)

    llm = MagicMock()
    ext = LearnerExtender(llm)
    result = ext.propose_primitive(
        {"puzzle_id": "tunable01",
         "train_pairs": [_pair([[1]], [[1]])]},
        stagnation_threshold=2,
    )
    assert result.status == "stagnated"
    llm.invoke.assert_not_called()


def test_propose_primitive_stagnation_disabled_with_threshold_zero(
        tmp_path, monkeypatch):
    """threshold=0 disables detection; LLM runs even with stagnated log."""
    log = _seed_log_with_stagnated_records(tmp_path, "force_run", n=5)
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
    proposal_json = json.dumps({
        "name": "id", "rationale": "id",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive(
        {"puzzle_id": "force_run",
         "train_pairs": [_pair([[1]], [[1]])]},
        stagnation_threshold=0,
    )
    assert result.status != "stagnated"
    assert ext.llm.invoke.call_count >= 1


def test_propose_primitive_stagnation_via_env_var(tmp_path, monkeypatch):
    """FOCI_EXTENDER_STAGNATION_THRESHOLD=2 lets a 2-record log skip."""
    log = _seed_log_with_stagnated_records(tmp_path, "envtest", n=2)
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
    monkeypatch.setenv("FOCI_EXTENDER_STAGNATION_THRESHOLD", "2")

    llm = MagicMock()
    ext = LearnerExtender(llm)
    result = ext.propose_primitive({
        "puzzle_id": "envtest",
        "train_pairs": [_pair([[1]], [[1]])],
    })
    assert result.status == "stagnated"
    llm.invoke.assert_not_called()


def test_propose_primitive_stagnation_corrupted_log_does_not_skip(
        tmp_path, monkeypatch):
    """A corrupted persistence log MUST NOT prevent a proposal attempt
    — bail to cold-start rather than leak the read failure."""
    log = tmp_path / "extender_proposals.jsonl"
    log.write_text("this is not jsonl at all\n{broken")
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
    proposal_json = json.dumps({
        "name": "id", "rationale": "id",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "corrupted",
        "train_pairs": [_pair([[1]], [[1]])],
    })
    # Either the log read returns [] (ignoring corruption) or the
    # try/except in propose_primitive eats it — either way, NOT stagnated.
    assert result.status != "stagnated"


def test_propose_primitive_stagnation_other_puzzles_dont_count(
        tmp_path, monkeypatch):
    """Records for OTHER puzzles in the log don't trigger stagnation
    on a fresh puzzle."""
    log = _seed_log_with_stagnated_records(tmp_path, "other01", n=5)
    monkeypatch.setattr(
        "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
    proposal_json = json.dumps({
        "name": "id", "rationale": "id",
        "code": "def _op_id(grid, params):\n    return grid",
        "params_for_puzzle": {},
    })
    ext = LearnerExtender(_fake_llm(proposal_json))
    result = ext.propose_primitive({
        "puzzle_id": "different_pid",
        "train_pairs": [_pair([[1]], [[1]])],
    })
    assert result.status != "stagnated"
    assert ext.llm.invoke.call_count >= 1
