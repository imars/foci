"""Tests for Phase 4 streaming lookup UX (per-result echoes).

Covers:
  * loki_tools.summarize_result produces the right one-liner per tool
  * on_lookup_result callback fires once per executed lookup in
    _run_lookup_loop, with the correct (lookup, result) tuple
  * Errors in the callback don't break the lookup loop (failure isolation)
"""
import pytest

from src.api import loki_tools as lt
from src.api.loki_planner import plan, LokiActionPlan


# ── summarize_result one-liners ────────────────────────────────────────────

class TestSummarizeResult:
    def test_read_file(self):
        s = lt.summarize_result(
            {"tool": "read_file", "args": {"path": "src/foo.py"}},
            {"path": "src/foo.py", "lines": ["a", "b", "c"],
             "total_lines": 47, "truncated": False},
        )
        assert "📄" in s
        assert "src/foo.py" in s
        assert "3/47" in s

    def test_read_file_truncated_marker(self):
        s = lt.summarize_result(
            {"tool": "read_file", "args": {"path": "big.py"}},
            {"path": "big.py", "lines": ["x"] * 500,
             "total_lines": 1200, "truncated": True},
        )
        assert "truncated" in s
        assert "500/1200" in s

    def test_grep(self):
        s = lt.summarize_result(
            {"tool": "grep", "args": {"pattern": "foo", "path": "src"}},
            {"matches": [{"path": "a", "line": 1, "text": "x"}] * 12,
             "truncated": False},
        )
        assert "🔍" in s
        assert "12 matches" in s

    def test_grep_capped(self):
        s = lt.summarize_result(
            {"tool": "grep", "args": {"pattern": "foo"}},
            {"matches": [{}] * 100, "truncated": True},
        )
        assert "capped" in s

    def test_glob(self):
        s = lt.summarize_result(
            {"tool": "glob", "args": {"pattern": "*.py"}},
            {"paths": ["a.py", "b.py", "c.py"], "truncated": False},
        )
        assert "📋" in s
        assert "3 paths" in s

    def test_list_dir(self):
        s = lt.summarize_result(
            {"tool": "list_dir", "args": {"path": "src/api"}},
            {"path": "src/api", "entries": [{}] * 14},
        )
        assert "📂" in s
        assert "14 entries" in s
        assert "src/api" in s

    def test_patch_file_validated(self):
        s = lt.summarize_result(
            {"tool": "patch_file", "args": {"path": "src/foo.py"}},
            {"status": "validated", "path": "src/foo.py",
             "diff": "--- a/src/foo.py\n+++ b/src/foo.py\n-old line\n+new line\n"},
        )
        assert "✏️" in s
        assert "src/foo.py" in s
        assert "2 line change" in s

    def test_write_file_validated(self):
        s = lt.summarize_result(
            {"tool": "write_file", "args": {"path": "src/new.py"}},
            {"status": "validated", "path": "src/new.py",
             "diff": "(new file)"},
        )
        assert "📝" in s
        assert "src/new.py" in s

    def test_error_result(self):
        s = lt.summarize_result(
            {"tool": "read_file", "args": {"path": "nope.py"}},
            {"error": "path 'nope.py' does not exist"},
        )
        assert "⚠️" in s
        assert "does not exist" in s

    def test_non_dict_result(self):
        s = lt.summarize_result(
            {"tool": "read_file", "args": {"path": "x.py"}},
            "not a dict",
        )
        assert "⚠️" in s


# ── on_lookup_result wired through the lookup loop ─────────────────────────

class _Resp:
    def __init__(self, text): self.content = text


class _StubLLM:
    """Returns a single read_file lookup on round 0, then a final reply."""
    def __init__(self, target_path: str):
        self._target = target_path
        self._calls = 0

    def invoke(self, prompt):
        self._calls += 1
        if self._calls == 1:
            # Build the lookups JSON via json.dumps to avoid f-string brace traps.
            import json as _json
            lookups = [{"tool": "read_file",
                        "args": {"path": self._target, "max_lines": 10}}]
            payload = {
                "reply": "", "actions": [], "run_pipeline": False,
                "lookups": lookups, "todos": [],
            }
            return _Resp(_json.dumps(payload))
        return _Resp(
            '{"reply":"Got it.","actions":[],"run_pipeline":false,'
            '"lookups":[],"todos":[]}'
        )


def test_on_lookup_result_fires_per_lookup(tmp_path, monkeypatch):
    """End-to-end: plan() invokes the callback once per executed lookup,
    with a (lookup, result) pair carrying the actual tool result."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "foo.py").write_text("hello\nworld\n")

    captured = []

    def _on_result(lookup, result):
        captured.append((lookup, result))

    plan(
        user_prompt="what's in src/foo.py",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=_StubLLM("src/foo.py"),
        on_lookup_result=_on_result,
    )

    assert len(captured) == 1, (
        f"expected 1 callback invocation, got {len(captured)}")
    lookup, result = captured[0]
    assert lookup["tool"] == "read_file"
    assert lookup["args"]["path"] == "src/foo.py"
    assert "lines" in result
    assert result["total_lines"] == 2


def test_on_lookup_result_callback_failure_isolated(tmp_path, monkeypatch):
    """If the callback raises, the lookup loop continues and the plan
    still returns. Failure isolation is the chat-path invariant."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "foo.py").write_text("hello\n")

    def _boom(lookup, result):
        raise RuntimeError("simulated callback failure")

    result_plan = plan(
        user_prompt="what's in src/foo.py",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=_StubLLM("src/foo.py"),
        on_lookup_result=_boom,
    )
    # Plan still returned with the final reply.
    assert isinstance(result_plan, LokiActionPlan)
    assert "Got it" in result_plan.reply or result_plan.reply  # non-empty


def test_on_lookup_result_optional_when_none(tmp_path, monkeypatch):
    """Backwards compat: callers that don't pass on_lookup_result still
    get a working plan() with no errors."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "foo.py").write_text("hello\n")

    result_plan = plan(
        user_prompt="what's in src/foo.py",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=_StubLLM("src/foo.py"),
        # on_lookup_result not provided
    )
    assert isinstance(result_plan, LokiActionPlan)
