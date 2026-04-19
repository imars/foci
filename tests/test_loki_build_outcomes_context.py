"""Tests for the build-outcomes guard in Loki's planner context.

The pomodoro E2E on 2026-04-19 exposed a hallucinated session recap:
every pipeline build turn errored, but Loki confidently described the
output file as written. This guard renders per-session pipeline
success/failure counts in the planner prompt so the LLM cannot claim
a build succeeded when it didn't.
"""


class _StubLLM:
    """Minimal LLM stand-in that just captures the prompt it saw."""

    def __init__(self, reply_text: str = "REPLY: ok"):
        self._reply = reply_text
        self._last_prompt = ""

    def invoke(self, prompt, **kw):
        self._last_prompt = prompt

        class R:
            content = ""
            usage_metadata = {}

        R.content = self._reply
        return R()

    def bind_tools(self, _tools):
        return self


# --- _build_context level -------------------------------------------------


def test_context_includes_build_outcomes_when_provided():
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 3,
        "succeeded": 1,
        "failed": 2,
        "recent_failures": [
            {"task_id": "abc12345", "prompt": "Build pomodoro", "status": "failed"},
        ],
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "attempts=3" in ctx
    assert "succeeded=1" in ctx
    assert "failed=2" in ctx
    assert "Build pomodoro" in ctx


def test_all_failed_triggers_do_not_claim_success_clause():
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 3, "succeeded": 0, "failed": 3,
        "recent_failures": [],
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "every build this session FAILED" in ctx
    assert "Do NOT claim" in ctx


def test_some_success_omits_the_do_not_claim_clause():
    """Partial success must NOT trip the guard — Loki should still
    be free to describe what actually worked."""
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 3, "succeeded": 1, "failed": 2,
        "recent_failures": [],
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "every build" not in ctx
    assert "Do NOT claim" not in ctx
    # But the tally still shows up so Loki sees the 2 failures.
    assert "failed=2" in ctx


def test_no_outcomes_means_no_block():
    from src.api.loki_planner import _build_context

    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=None,
    )
    assert "Pipeline builds this session" not in ctx


def test_empty_recent_failures_list_is_fine():
    """Zero-attempts edge case should be a silent no-op."""
    from src.api.loki_planner import _build_context

    # Empty-but-present dict shouldn't raise.
    outcomes = {
        "attempts": 0, "succeeded": 0, "failed": 0,
        "recent_failures": [],
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    # Still renders the tally (attempts=0) so the absence is unambiguous
    # rather than silently omitted.
    assert "attempts=0" in ctx


# --- plan() end-to-end ----------------------------------------------------


def test_plan_threads_build_outcomes_into_prompt():
    from src.api.loki_planner import plan

    llm = _StubLLM()
    outcomes = {
        "attempts": 3, "succeeded": 0, "failed": 3,
        "recent_failures": [
            {"task_id": "c4aa9533", "prompt": "Build pomodoro timer", "status": "failed"},
            {"task_id": "112cfbf7", "prompt": "Add task list", "status": "failed"},
            {"task_id": "e78b33f0", "prompt": "Track today", "status": "failed"},
        ],
    }
    plan(
        user_prompt="what did we build today?",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
        build_outcomes=outcomes,
    )
    assert "attempts=3" in llm._last_prompt
    assert "succeeded=0" in llm._last_prompt
    assert "every build this session FAILED" in llm._last_prompt
    assert "c4aa9533" in llm._last_prompt


def test_plan_backwards_compatible_without_build_outcomes():
    """Callers predating this change must keep working without
    passing build_outcomes."""
    from src.api.loki_planner import plan

    llm = _StubLLM()
    plan(
        user_prompt="hi",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1, llm=llm,
    )
    assert "Pipeline builds this session" not in llm._last_prompt


# --- last_build rendering ------------------------------------------------
#
# The equation-solver E2E on 2026-04-19 showed Loki hallucinating a file
# size ("1,024 lines") for a known output path that was in fact 91 lines /
# 1880 bytes. These tests pin the fix: when build_outcomes.last_build is
# populated with live filesystem stats, Loki's prompt carries the numbers
# verbatim with an explicit instruction not to guess.


def test_context_renders_last_build_stats_when_present():
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 1, "succeeded": 1, "failed": 0,
        "recent_failures": [],
        "last_build": {
            "path": "out/equation-solver/v1/equation-solver.html",
            "bytes": 1880,
            "lines": 91,
        },
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "out/equation-solver/v1/equation-solver.html" in ctx
    assert "1880 bytes" in ctx
    assert "91 lines" in ctx
    # The do-not-guess instruction must land in the prompt; that's the
    # whole point of surfacing the numbers.
    assert "do NOT" in ctx or "do not" in ctx.lower()


def test_context_omits_last_build_block_when_absent():
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 1, "succeeded": 1, "failed": 0,
        "recent_failures": [],
        # last_build missing — prior shape, still valid.
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "Last successful build" not in ctx


def test_context_handles_oversized_file_with_null_line_count():
    """_last_build_stat returns lines=None for >10MB files; the
    prompt should still render bytes and not crash on the null."""
    from src.api.loki_planner import _build_context

    outcomes = {
        "attempts": 1, "succeeded": 1, "failed": 0,
        "recent_failures": [],
        "last_build": {
            "path": "out/huge/blob.bin",
            "bytes": 12_345_678,
            "lines": None,
        },
    }
    ctx = _build_context(
        conversation_history=[], notes=[], deferred=[],
        build_outcomes=outcomes,
    )
    assert "12345678 bytes" in ctx
    assert "lines=?" in ctx


# --- _last_build_stat filesystem read -----------------------------------


def test_last_build_stat_reads_live_from_disk(tmp_path):
    """The stat helper must count bytes and lines from the actual file,
    not from a cached number. Regression against the hallucination:
    if we trusted a stored value and the file changed, we'd be wrong
    again."""
    from src.api.runtime_wrapper import EventEmittingRuntime

    target = tmp_path / "out" / "equation-solver" / "v1" / "equation-solver.html"
    target.parent.mkdir(parents=True)
    target.write_text("<html>\n<body>\nhi\n</body>\n</html>\n")
    expected_bytes = target.stat().st_size
    expected_lines = 5  # five newlines

    class _FakeMem:
        def __init__(self, path):
            self._path = path

        def get(self, key, default=None):
            if key.endswith("loki_last_output_path"):
                return self._path
            return default

    # Bind the methods as if on an instance without running __init__.
    inst = EventEmittingRuntime.__new__(EventEmittingRuntime)
    inst._get_memory = lambda: _FakeMem(str(target))
    inst._ctx_key = lambda name, session_id=None: f"{session_id}:{name}"

    out = EventEmittingRuntime._last_build_stat(inst, "sess-1")
    assert out is not None
    assert out["path"] == str(target)
    assert out["bytes"] == expected_bytes
    assert out["lines"] == expected_lines


def test_last_build_stat_returns_none_when_path_missing(tmp_path):
    from src.api.runtime_wrapper import EventEmittingRuntime

    class _FakeMem:
        def get(self, key, default=None):
            return default

    inst = EventEmittingRuntime.__new__(EventEmittingRuntime)
    inst._get_memory = lambda: _FakeMem()
    inst._ctx_key = lambda name, session_id=None: f"{session_id}:{name}"

    assert EventEmittingRuntime._last_build_stat(inst, "sess-1") is None


def test_last_build_stat_returns_none_when_file_gone(tmp_path):
    """If the path stored in memory no longer exists on disk (e.g.
    user deleted out/), return None rather than fabricate stats."""
    from src.api.runtime_wrapper import EventEmittingRuntime

    class _FakeMem:
        def get(self, key, default=None):
            if key.endswith("loki_last_output_path"):
                return str(tmp_path / "does-not-exist.html")
            return default

    inst = EventEmittingRuntime.__new__(EventEmittingRuntime)
    inst._get_memory = lambda: _FakeMem()
    inst._ctx_key = lambda name, session_id=None: f"{session_id}:{name}"

    assert EventEmittingRuntime._last_build_stat(inst, "sess-1") is None
