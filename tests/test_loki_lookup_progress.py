"""Tests for the lookup-progress callback (focus_018+ inc.4).

Verifies the planner invokes the supplied `on_lookup_round` callback
exactly once per round of lookups, with the lookup list, before any
tools execute. Also covers the describe_lookup helper used by the
runtime to render a one-line UI message.
"""
from typing import List

import pytest

from src.api import loki_planner
from src.api.loki_tools import describe_lookup


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _ScriptedLLM:
    model_name = "fake"

    def __init__(self, responses: List[str]):
        self._responses = list(responses)

    def invoke(self, prompt: str) -> _FakeResponse:
        if not self._responses:
            raise AssertionError("LLM called more times than scripted")
        return _FakeResponse(self._responses.pop(0))


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "config.py").write_text("PORT = 7860\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.reflection.engine.analyze", lambda: [], raising=False)
    monkeypatch.setattr("src.reflection.engine.format_reflections",
                        lambda _r: "", raising=False)
    return tmp_path


# ─── describe_lookup helper ─────────────────────────────────────────────────

def test_describe_lookup_read_file():
    out = describe_lookup({"tool": "read_file", "args": {"path": "src/x.py"}})
    assert out == "read_file(src/x.py)"


def test_describe_lookup_grep():
    out = describe_lookup({"tool": "grep", "args": {"pattern": "TODO", "path": "src"}})
    assert out == "grep('TODO' in src)"


def test_describe_lookup_glob():
    out = describe_lookup({"tool": "glob", "args": {"pattern": "**/*.py"}})
    assert out == "glob('**/*.py')"


def test_describe_lookup_list_dir_default_path():
    out = describe_lookup({"tool": "list_dir", "args": {}})
    assert out == "list_dir(.)"


def test_describe_lookup_unknown_tool():
    out = describe_lookup({"tool": "weird", "args": {"x": 1}})
    assert "weird" in out


# ─── Callback invocation in the planner loop ───────────────────────────────

def test_no_lookups_means_callback_never_fires(project):
    llm = _ScriptedLLM(['{"reply": "hi", "lookups": []}'])
    calls: List[List[dict]] = []

    loki_planner.plan(
        user_prompt="hello", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        on_lookup_round=lambda lks: calls.append(lks),
    )
    assert calls == []


def test_callback_fires_once_per_round_with_planned_lookups(project):
    llm = _ScriptedLLM([
        '{"reply": "", "lookups": [{"tool": "read_file", "args": {"path": "src/config.py"}}, {"tool": "list_dir", "args": {"path": "src"}}]}',
        '{"reply": "got it", "lookups": []}',
    ])
    calls: List[List[dict]] = []

    plan = loki_planner.plan(
        user_prompt="check it", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        on_lookup_round=lambda lks: calls.append(lks),
    )
    assert plan.reply == "got it"
    assert len(calls) == 1
    assert len(calls[0]) == 2
    assert calls[0][0]["tool"] == "read_file"
    assert calls[0][1]["tool"] == "list_dir"


def test_callback_fires_per_round_when_planner_chains_lookups(project):
    """Two rounds of lookups → callback fires twice, in order."""
    llm = _ScriptedLLM([
        '{"reply": "", "lookups": [{"tool": "read_file", "args": {"path": "src/config.py"}}]}',
        '{"reply": "", "lookups": [{"tool": "list_dir", "args": {"path": "src"}}]}',
        '{"reply": "done", "lookups": []}',
    ])
    calls: List[List[dict]] = []

    loki_planner.plan(
        user_prompt="dig", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        on_lookup_round=lambda lks: calls.append(lks),
    )
    assert len(calls) == 2
    assert calls[0][0]["tool"] == "read_file"
    assert calls[1][0]["tool"] == "list_dir"


def test_callback_exception_does_not_break_planner(project):
    """A broken callback must not abort the planning turn."""
    llm = _ScriptedLLM([
        '{"reply": "", "lookups": [{"tool": "read_file", "args": {"path": "src/config.py"}}]}',
        '{"reply": "ok", "lookups": []}',
    ])

    def boom(_lookups):
        raise RuntimeError("UI bus is dead")

    plan = loki_planner.plan(
        user_prompt="check", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        on_lookup_round=boom,
    )
    assert plan.reply == "ok"


def test_callback_omitted_is_fine(project):
    """Backwards-compat: existing callers that don't pass the kwarg still work."""
    llm = _ScriptedLLM([
        '{"reply": "", "lookups": [{"tool": "read_file", "args": {"path": "src/config.py"}}]}',
        '{"reply": "ok", "lookups": []}',
    ])
    plan = loki_planner.plan(
        user_prompt="check", conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
    )
    assert plan.reply == "ok"
