"""Session-scoped slug-hint carrying tests (part b of PR #327 follow-up).

Regression guard for the conversational slug-stickiness finding on the
equation-solver E2E (worktree unruffled-franklin-e0284b, 2026-04-19).
Part (a) — path-pinning when the prompt names ``out/<slug>/...`` —
landed in PR #327. Part (b) — covered here — carries the last
successful slug forward so follow-ups like "fix that bug" without any
path mention stay on the same project instead of spawning a fresh slug.

Layers under test:

1. ``_session_build_outcomes`` reports ``last_successful_slug`` (the
   slug of the most recent ``complete`` entry).
2. ``loki_planner.plan`` stamps ``slug_hint`` onto the plan when
   ``run_pipeline=true`` AND outcomes carry a last successful slug.
3. ``PARuntime._generate_task_slug`` honors the hint above the LLM pick
   but below an explicit ``out/<slug>/`` path in the prompt.
"""
from pathlib import Path

import pytest


# --- layer 1: _session_build_outcomes ------------------------------------


class _FakeMem:
    """Minimal memory stand-in with get/set for _session_build_outcomes."""

    def __init__(self):
        self._d = {}

    def get(self, key, default=None):
        return self._d.get(key, default)

    def set(self, key, value):
        self._d[key] = value


def _make_wrapper_with_mem(mem):
    """Build a stub RuntimeWrapper bound to just the outcome helpers.

    We avoid instantiating RuntimeWrapper directly because its __init__
    is heavy (LLM providers, buses, session store). Binding the two
    unbound methods onto a stub object exercises the exact code paths
    without the rest of the machinery.
    """
    from src.api.runtime_wrapper import EventEmittingRuntime as RuntimeWrapper

    stub = type("S", (), {})()
    stub._get_memory = lambda: mem
    stub._ctx_key = lambda prefix, sid: f"{prefix}:{sid}"
    stub._BUILD_OUTCOMES_CAP = RuntimeWrapper._BUILD_OUTCOMES_CAP
    stub._append_build_outcome = (
        RuntimeWrapper._append_build_outcome.__get__(stub))
    stub._session_build_outcomes = (
        RuntimeWrapper._session_build_outcomes.__get__(stub))
    # _last_build_stat was added in #329; it's called from the summariser
    # when any build succeeded. We don't care about its return value here
    # (the concern is the slug field), so stub it to None.
    stub._last_build_stat = lambda _sid: None
    return stub


def test_outcomes_exposes_last_successful_slug():
    mem = _FakeMem()
    wrap = _make_wrapper_with_mem(mem)
    wrap._append_build_outcome(
        "sess1", "t1" * 6, "build equation solver",
        "complete", slug="equation-solver")
    summary = wrap._session_build_outcomes("sess1")
    assert summary is not None
    assert summary["last_successful_slug"] == "equation-solver"
    assert summary["succeeded"] == 1
    assert summary["failed"] == 0


def test_outcomes_picks_most_recent_successful_slug():
    """Later successes supersede earlier ones."""
    mem = _FakeMem()
    wrap = _make_wrapper_with_mem(mem)
    wrap._append_build_outcome("s1", "a" * 12, "p1", "complete", slug="older")
    wrap._append_build_outcome("s1", "b" * 12, "p2", "failed", slug="broken")
    wrap._append_build_outcome("s1", "c" * 12, "p3", "complete", slug="newer")
    summary = wrap._session_build_outcomes("s1")
    assert summary["last_successful_slug"] == "newer"


def test_outcomes_ignores_slug_from_failed_runs():
    mem = _FakeMem()
    wrap = _make_wrapper_with_mem(mem)
    wrap._append_build_outcome("s1", "a" * 12, "p", "failed", slug="doomed")
    summary = wrap._session_build_outcomes("s1")
    # All attempts failed → last_successful_slug must be None, never
    # the slug of a failed run.
    assert summary["last_successful_slug"] is None
    assert summary["failed"] == 1


def test_outcomes_returns_none_for_empty_ledger():
    mem = _FakeMem()
    wrap = _make_wrapper_with_mem(mem)
    assert wrap._session_build_outcomes("no-such-session") is None


def test_outcomes_missing_slug_field_on_old_entries_is_graceful():
    """Pre-existing ledger entries (before this field was added) must
    not break the summariser — they just contribute nothing to the hint.
    """
    mem = _FakeMem()
    wrap = _make_wrapper_with_mem(mem)
    key = wrap._ctx_key("loki_build_outcomes", "s1")
    mem.set(key, [
        {"task_id": "legacy12345", "status": "complete",
         "prompt": "old entry", "ts": 1.0},
    ])
    summary = wrap._session_build_outcomes("s1")
    assert summary is not None
    assert summary["succeeded"] == 1
    assert summary["last_successful_slug"] is None


# --- layer 2: loki_planner.plan stamps slug_hint -------------------------


class _StubLLM:
    def __init__(self, reply: str):
        self._reply = reply

    def invoke(self, _prompt, **_kw):
        class R:
            content = ""
            usage_metadata = {}

        R.content = self._reply
        return R()

    def bind_tools(self, _tools):
        return self


def test_plan_stamps_slug_hint_when_pipeline_dispatched():
    from src.api.loki_planner import plan

    llm = _StubLLM('{"reply": "building", "run_pipeline": true}')
    outcomes = {
        "attempts": 1, "succeeded": 1, "failed": 0,
        "recent_failures": [],
        "last_successful_slug": "equation-solver",
    }
    result = plan(
        user_prompt="fix that bug",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
        build_outcomes=outcomes,
    )
    assert result.run_pipeline is True
    assert result.slug_hint == "equation-solver"


def test_plan_does_not_stamp_slug_hint_without_pipeline():
    """Chat-only turns shouldn't carry a slug — nothing consumes it."""
    from src.api.loki_planner import plan

    llm = _StubLLM('{"reply": "just chatting", "run_pipeline": false}')
    outcomes = {
        "attempts": 1, "succeeded": 1, "failed": 0,
        "recent_failures": [],
        "last_successful_slug": "equation-solver",
    }
    result = plan(
        user_prompt="how are you?",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
        build_outcomes=outcomes,
    )
    assert result.run_pipeline is False
    assert result.slug_hint is None


def test_plan_does_not_stamp_when_no_prior_success():
    from src.api.loki_planner import plan

    llm = _StubLLM('{"reply": "building", "run_pipeline": true}')
    outcomes = {
        "attempts": 2, "succeeded": 0, "failed": 2,
        "recent_failures": [],
        "last_successful_slug": None,
    }
    result = plan(
        user_prompt="build it",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
        build_outcomes=outcomes,
    )
    assert result.run_pipeline is True
    assert result.slug_hint is None


def test_plan_missing_build_outcomes_is_safe():
    from src.api.loki_planner import plan

    llm = _StubLLM('{"reply": "building", "run_pipeline": true}')
    result = plan(
        user_prompt="build something",
        conversation_history=[], notes=[], deferred=[],
        proactivity=2, llm=llm,
    )
    assert result.slug_hint is None


# --- layer 3: _generate_task_slug honors the hint ------------------------


class _FailLLM:
    """LLM stub that asserts if invoked — proves the hint short-circuits."""

    class _Inner:
        def invoke(self, *_a, **_kw):
            raise AssertionError(
                "LLM must not be called when slug_hint carries the slug"
            )

    def get_llm(self, remote: bool = True):
        return self._Inner()


class _StaticLLM:
    """LLM stub that returns a fixed slug — used to confirm fallthrough."""

    def __init__(self, text: str):
        self._text = text

    class _Inner:
        def __init__(self, text):
            self._text = text

        def invoke(self, *_a, **_kw):
            return type("R", (), {"content": self._text})()

    def get_llm(self, remote: bool = True):
        return self._Inner(self._text)


@pytest.fixture
def out_with_equation_solver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "equation-solver").mkdir()
    (out / "equation-solver" / "v1").mkdir()
    (out / "equation-solver" / "v1" / "equation-solver.html").write_text(
        "<html></html>", encoding="utf-8"
    )
    return out


def _bind_slug_method(out_dir, llm):
    from src.runtime.pa_runtime import PARuntime

    stub = type("S", (), {})()
    stub.out_dir = Path(out_dir)
    stub.llm_provider = llm
    stub._generate_task_slug = PARuntime._generate_task_slug.__get__(stub)
    return stub


def test_carried_slug_wins_over_llm_pick_without_path_mention(
        out_with_equation_solver):
    """T6 shape: 'Just edit the existing file in place' — no path
    mention, so extract_pinned_slug returns empty and the hint must
    win over whatever the LLM would pick.
    """
    stub = _bind_slug_method(out_with_equation_solver, _FailLLM())
    slug = stub._generate_task_slug(
        "Just edit the existing file in place",
        slug_hint="equation-solver",
    )
    assert slug == "equation-solver"


def test_explicit_path_beats_carried_slug(out_with_equation_solver):
    """Path-pinning (PR #327) must still take precedence over the hint.
    Otherwise a user who explicitly redirects to a different slug gets
    the old one silently reused.
    """
    (out_with_equation_solver / "other-project").mkdir()
    stub = _bind_slug_method(out_with_equation_solver, _FailLLM())
    slug = stub._generate_task_slug(
        "redirect to out/other-project/v1/other-project.html",
        slug_hint="equation-solver",
    )
    assert slug == "other-project"


def test_no_hint_falls_through_to_llm_pick(out_with_equation_solver):
    """When there's no prior successful build AND no path mention,
    the LLM pick still runs — we must not short-circuit the picker.
    """
    stub = _bind_slug_method(out_with_equation_solver, _StaticLLM("llm-picked"))
    slug = stub._generate_task_slug("add a counter")
    assert slug == "llm-picked"


def test_empty_hint_is_ignored(out_with_equation_solver):
    stub = _bind_slug_method(out_with_equation_solver, _StaticLLM("llm-picked"))
    slug = stub._generate_task_slug("add a counter", slug_hint="")
    assert slug == "llm-picked"


def test_hint_is_sanitized(out_with_equation_solver):
    """Hints come from prior ledger entries but the sanitisation is
    defensive — weird characters or a stray version suffix must be
    cleaned, never echoed verbatim into a directory name.
    """
    stub = _bind_slug_method(out_with_equation_solver, _FailLLM())
    slug = stub._generate_task_slug(
        "add a counter",
        slug_hint="Equation Solver v3!!",
    )
    # lowercased, non-alphanumerics → '-', collapsed, -vN stripped.
    assert slug == "equation-solver"
