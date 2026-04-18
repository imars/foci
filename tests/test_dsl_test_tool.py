"""Tests for the DSL test-tool protocol used by the ARC inference loop.

Two layers are covered:
  - `test_program` / `format_test_report` in src/transformers/dsl.py
  - `_parse_test_blocks` + `_llm_call_with_test_tool` on LearnerAgent,
    which drives the inline ```test protocol during iterative solving.
"""
from unittest.mock import MagicMock

import pytest

from src.transformers.dsl import (
    run_program_on_examples as run_program,
    format_test_report,
)
from src.agents.learner import LearnerAgent


# ── test_program helper ─────────────────────────────────────────────


def test_test_program_all_match():
    examples = [
        {"input": [[1, 2, 3], [4, 5, 6]], "output": [[3, 2, 1], [6, 5, 4]]},
        {"input": [[7, 8], [9, 0]],       "output": [[8, 7], [0, 9]]},
    ]
    report = run_program([{"op": "flip_h", "params": {}}], examples)
    assert report["all_match"] is True
    assert report["match_count"] == 2
    assert report["pair_count"] == 2
    assert all(r["status"] == "match" for r in report["results"])


def test_test_program_shape_mismatch():
    examples = [
        {"input": [[1, 2, 3], [4, 5, 6]], "output": [[3, 2, 1], [6, 5, 4]]},
    ]
    report = run_program([{"op": "rot90", "params": {}}], examples)
    assert report["all_match"] is False
    r0 = report["results"][0]
    assert r0["status"] == "shape_mismatch"
    assert r0["expected_shape"] == [2, 3]
    assert r0["actual_shape"] == [3, 2]


def test_test_program_cell_mismatch_records_diffs():
    examples = [
        {"input": [[1, 2], [3, 4]], "output": [[9, 2], [3, 4]]},
    ]
    # identity-ish program: two ops that cancel → input == output
    report = run_program(
        [{"op": "flip_h", "params": {}}, {"op": "flip_h", "params": {}}],
        examples,
    )
    r0 = report["results"][0]
    assert r0["status"] == "cell_mismatch"
    assert r0["mismatch_cells"] == 1
    assert r0["sample_diffs"] == [[0, 0, 9, 1]]


def test_test_program_unknown_op_reports_error():
    examples = [{"input": [[0]], "output": [[0]]}]
    report = run_program([{"op": "bogus_op", "params": {}}], examples)
    assert report["all_match"] is False
    assert report["results"][0]["status"] == "error"
    assert "bogus_op" in report["results"][0]["error"]


def test_test_program_rejects_non_list():
    report = run_program("not a list", [])  # type: ignore[arg-type]
    assert report["all_match"] is False
    assert report["error"] is not None


def test_format_test_report_reads_cleanly():
    examples = [
        {"input": [[1, 2]], "output": [[2, 1]]},
        {"input": [[3, 4]], "output": [[3, 4]]},
    ]
    report = run_program([{"op": "flip_h", "params": {}}], examples)
    out = format_test_report(report)
    assert "1/2 train pairs" in out
    assert "pair 0: match" in out
    assert "pair 1" in out and ("cell" in out or "mismatch" in out)


# ── _parse_test_blocks ──────────────────────────────────────────────


def test_parse_test_blocks_basic():
    text = (
        "Thinking about this...\n"
        "```test\n"
        '{"program": [{"op": "flip_h", "params": {}}]}\n'
        "```\n"
        "Let's see what that gives."
    )
    learner = LearnerAgent(llm=None)
    progs = learner._parse_test_blocks(text)
    assert len(progs) == 1
    assert progs[0] == [{"op": "flip_h", "params": {}}]


def test_parse_test_blocks_bare_list_body():
    text = (
        "```test\n"
        '[{"op": "rot90", "params": {}}]\n'
        "```"
    )
    learner = LearnerAgent(llm=None)
    progs = learner._parse_test_blocks(text)
    assert progs == [[{"op": "rot90", "params": {}}]]


def test_parse_test_blocks_multiple_and_skips_bad():
    text = (
        "```test\n{not json}\n```\n"
        "```test\n"
        '{"program": [{"op": "flip_v", "params": {}}]}\n'
        "```\n"
        "```test\n"
        '{"program": "not-a-list"}\n'
        "```\n"
    )
    learner = LearnerAgent(llm=None)
    progs = learner._parse_test_blocks(text)
    assert progs == [[{"op": "flip_v", "params": {}}]]


def test_parse_test_blocks_empty():
    learner = LearnerAgent(llm=None)
    assert learner._parse_test_blocks("") == []
    assert learner._parse_test_blocks("no fences here") == []


# ── _llm_call_with_test_tool ────────────────────────────────────────


class _ScriptedStore:
    """Fake store that returns canned LLM responses in order and
    records the prompts it saw."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.prompts = []

    def llm_call(self, llm, prompt, **kwargs):
        self.prompts.append(prompt)
        if not self._responses:
            raise AssertionError("llm_call invoked more times than scripted")
        return self._responses.pop(0)


def _ex(inp, out):
    return {"input": inp, "output": out}


def test_llm_call_with_test_tool_runs_then_commits():
    """LLM emits one ```test block, then commits candidates on turn 2."""
    learner = LearnerAgent(llm=None)
    examples = [_ex([[1, 2], [3, 4]], [[2, 1], [4, 3]])]

    test_block = (
        "Let me try flipping horizontally.\n"
        "```test\n"
        '{"program": [{"op": "flip_h", "params": {}}]}\n'
        "```"
    )
    commit_block = (
        '{"candidates": [{"rule": "flip h", "dsl_tokens": ["flip_h"], '
        '"predicted_output": [[0]]}], "best": 0, "status": "committed"}'
    )
    store = _ScriptedStore([test_block, commit_block])

    text, tests_run = learner._llm_call_with_test_tool(
        llm=MagicMock(),
        store=store,
        system_prompt="SYSTEM",
        user_msg="USER",
        train_examples=examples,
        max_test_rounds=4,
    )
    assert tests_run == 1
    assert "candidates" in text
    assert len(store.prompts) == 2
    # Follow-up prompt should include the test report
    assert "all train pairs match" in store.prompts[1]
    assert "YOUR LAST RESPONSE" in store.prompts[1]


def test_llm_call_with_test_tool_forces_commit_when_budget_exhausted():
    """LLM keeps emitting test blocks; after budget we force commit."""
    learner = LearnerAgent(llm=None)
    examples = [_ex([[1, 2], [3, 4]], [[2, 1], [4, 3]])]

    test_block = (
        "```test\n"
        '{"program": [{"op": "flip_h", "params": {}}]}\n'
        "```"
    )
    # Budget is 2: after 2 tests the LLM is forced; it commits on turn 3.
    commit_block = (
        '{"candidates": [{"rule": "flip h", "dsl_tokens": ["flip_h"], '
        '"predicted_output": [[0]]}], "best": 0, "status": "committed"}'
    )
    store = _ScriptedStore([test_block, test_block, commit_block])

    text, tests_run = learner._llm_call_with_test_tool(
        llm=MagicMock(),
        store=store,
        system_prompt="SYSTEM",
        user_msg="USER",
        train_examples=examples,
        max_test_rounds=2,
    )
    assert tests_run == 2
    assert "candidates" in text
    # The final prompt (turn 3) should contain the exhaustion warning
    assert "Test budget exhausted" in store.prompts[2]


def test_llm_call_with_test_tool_exits_on_stubborn_test_after_force():
    """If the LLM ignores the forced-commit instruction and still emits
    a test block, we bail out instead of looping forever."""
    learner = LearnerAgent(llm=None)
    examples = [_ex([[1]], [[1]])]
    test_block = (
        "```test\n"
        '{"program": [{"op": "flip_h", "params": {}}]}\n'
        "```"
    )
    # 3 test responses: after turn 2 we force; turn 3 we bail.
    store = _ScriptedStore([test_block, test_block, test_block])

    text, tests_run = learner._llm_call_with_test_tool(
        llm=MagicMock(),
        store=store,
        system_prompt="SYSTEM",
        user_msg="USER",
        train_examples=examples,
        max_test_rounds=2,
    )
    # 2 tests ran; turn 3 test block was ignored and we returned.
    assert tests_run == 2
    assert "```test" in text
    assert len(store.prompts) == 3


def test_llm_call_with_test_tool_no_test_block_single_call():
    """If the LLM commits on the first turn, wrapper makes one LLM call."""
    learner = LearnerAgent(llm=None)
    commit_block = (
        '{"candidates": [{"rule": "direct", "dsl_tokens": [], '
        '"predicted_output": [[1]]}], "best": 0, "status": "committed"}'
    )
    store = _ScriptedStore([commit_block])
    text, tests_run = learner._llm_call_with_test_tool(
        llm=MagicMock(),
        store=store,
        system_prompt="SYSTEM",
        user_msg="USER",
        train_examples=[_ex([[1]], [[1]])],
        max_test_rounds=4,
    )
    assert tests_run == 0
    assert len(store.prompts) == 1
    assert text == commit_block
