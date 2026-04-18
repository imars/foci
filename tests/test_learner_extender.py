"""Tests for LearnerExtender — primitive proposer."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.agents.learner_extender import (
    LearnerExtender,
    PrimitiveProposal,
    _code_safety_violations,
    _extract_json,
    _evaluate_code,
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


# ---------- code evaluation ----------


def _pair(inp, out):
    return {"input": inp, "output": out}


def test_evaluate_code_identity():
    code = "def _op_identity(grid, params):\n    return grid"
    train = [_pair([[1, 2], [3, 4]], [[1, 2], [3, 4]])]
    status, err, matches, total, name = _evaluate_code(code, {}, train)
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
    status, err, matches, total, _ = _evaluate_code(code, {}, train)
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
    _, _, matches, total, _ = _evaluate_code(code, {}, train)
    assert matches == 1
    assert total == 2


def test_evaluate_exec_error():
    code = "def _op_broken(grid, params):\n    syntax ??? error"
    status, err, *_ = _evaluate_code(code, {}, [])
    assert status == "exec_error"
    assert "Error" in err or "error" in err


def test_evaluate_banned_code_blocked():
    code = (
        "import os\n"
        "def _op_bad(grid, params):\n"
        "    os.system('echo hi')\n"
        "    return grid\n"
    )
    status, err, *_ = _evaluate_code(code, {}, [])
    assert status == "banned_code"
    assert "import" in err or "os." in err


def test_evaluate_no_function():
    code = "x = 5"
    status, *_ = _evaluate_code(code, {}, [])
    assert status == "no_function"


def test_evaluate_runtime_exception_is_miss_not_crash():
    # Code that raises on the grid — should not crash, just miss.
    code = (
        "def _op_raiser(grid, params):\n"
        "    raise ValueError('nope')\n"
    )
    train = [_pair([[1]], [[1]])]
    status, err, matches, total, _ = _evaluate_code(code, {}, train)
    assert status == "evaluated"
    assert matches == 0
    assert total == 1


def test_evaluate_params_pass_through():
    code = (
        "def _op_add(grid, params):\n"
        "    return grid + params.get('k', 0)\n"
    )
    train = [_pair([[1, 2]], [[3, 4]])]
    _, _, matches, _, _ = _evaluate_code(code, {"k": 2}, train)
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
