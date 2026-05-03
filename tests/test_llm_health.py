"""Tests for the LLM health-check module (`src.runtime.llm_health`).

Pure-logic tests — the provider pool is stubbed via monkeypatch so we
never make real network calls. Covers:

* probe_pool: success / failure path, latency capture, ok-first sort
* round_robin_scenarios: matrix shape, expectation evaluation,
  unhealthy-provider exclusion when only_healthy=True
* renderers: markdown + plain output don't crash on edge cases
  (empty pool, all-pass, mixed)
* expectation evaluator: each branch (run_pipeline / dispatch /
  reply-length / lookup-or-reply / developer-aware)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, List
from unittest.mock import patch

import pytest

from src.runtime import llm_health
from src.runtime.llm_health import (
    DEFAULT_SCENARIOS,
    ProbeResult,
    ScenarioResult,
    _evaluate_expectations,
    probe_pool,
    render_matrix_table,
    render_probe_table,
    round_robin_scenarios,
    to_json,
)


# ─── Stub LLMs and pool ────────────────────────────────────────────────────


class _OkLLM:
    def __init__(self, latency_s: float = 0.0):
        self._latency_s = latency_s

    def invoke(self, _prompt):
        if self._latency_s:
            import time
            time.sleep(self._latency_s)

        class _R:
            content = "ok"
        return _R()


class _FailLLM:
    def __init__(self, msg: str = "boom"):
        self._msg = msg

    def invoke(self, _prompt):
        raise RuntimeError(self._msg)


@pytest.fixture
def stub_pool(monkeypatch):
    """Replace `_build_provider_pool` with a controllable stub.

    Tests configure the stub by setting `_pool_data` on the returned
    holder; the module always pulls from there. This lets each test
    keep its own provider mix without touching real env keys."""
    holder = {"pool": {}}

    def _fake_pool():
        return dict(holder["pool"])

    monkeypatch.setattr(
        "src.runtime.llm_provider._build_provider_pool",
        _fake_pool,
    )
    return holder


# ─── probe_pool ────────────────────────────────────────────────────────────


def test_probe_pool_returns_empty_when_no_providers(stub_pool):
    stub_pool["pool"] = {}
    assert probe_pool() == []


def test_probe_pool_records_success_with_latency(stub_pool):
    stub_pool["pool"] = {"cerebras": _OkLLM()}
    [r] = probe_pool()
    assert r.name == "cerebras"
    assert r.ok is True
    assert r.latency_ms >= 0
    assert r.detail == ""


def test_probe_pool_records_failure_with_first_error_line(stub_pool):
    stub_pool["pool"] = {"deepseek": _FailLLM("Insufficient Balance\n…long body…")}
    [r] = probe_pool()
    assert r.ok is False
    assert "Insufficient Balance" in r.detail
    # First-line truncation rule — multi-line errors don't blow the
    # report.
    assert "\n" not in r.detail


def test_probe_pool_sorts_ok_first_then_by_latency(stub_pool):
    stub_pool["pool"] = {
        "slow_ok": _OkLLM(latency_s=0.05),
        "fast_fail": _FailLLM(),
        "fast_ok": _OkLLM(latency_s=0.0),
    }
    results = probe_pool()
    names = [r.name for r in results]
    # ok ones come first (in latency order), failures last
    assert names[:2] == ["fast_ok", "slow_ok"]
    assert names[-1] == "fast_fail"


# ─── _evaluate_expectations ────────────────────────────────────────────────


@dataclass
class _StubPlan:
    """Just enough of LokiActionPlan to drive _evaluate_expectations."""
    reply: str = ""
    actions: List[dict] = field(default_factory=list)
    run_pipeline: bool = False
    lookups: List[dict] = field(default_factory=list)


def test_expectations_run_pipeline_match():
    ok, notes = _evaluate_expectations(
        _StubPlan(run_pipeline=False), {"run_pipeline": False}
    )
    assert ok and notes == ""


def test_expectations_run_pipeline_mismatch_is_informational():
    """run_pipeline mismatch is recorded in notes but not treated as a
    hard failure — we want to SEE drift in the matrix without a
    minor-wording difference flipping a provider to red."""
    ok, notes = _evaluate_expectations(
        _StubPlan(run_pipeline=True), {"run_pipeline": False}
    )
    assert ok is True
    assert "run_pipeline=True" in notes


def test_expectations_dispatch_required_fails_without_actions():
    ok, notes = _evaluate_expectations(
        _StubPlan(run_pipeline=False, actions=[]),
        {"run_pipeline_or_actions": True},
    )
    assert ok is False
    assert "no dispatch" in notes


def test_expectations_dispatch_required_passes_with_actions():
    ok, _ = _evaluate_expectations(
        _StubPlan(actions=[{"agent": "coder"}]),
        {"run_pipeline_or_actions": True},
    )
    assert ok is True


def test_expectations_min_reply_len():
    ok, notes = _evaluate_expectations(
        _StubPlan(reply="hi"), {"min_reply_len": 5}
    )
    assert ok is False
    assert "too short" in notes


def test_expectations_developer_aware_action_route():
    ok, notes = _evaluate_expectations(
        _StubPlan(actions=[{"agent": "developer", "task": "x"}]),
        {"developer_aware": True},
    )
    assert ok is True
    assert notes == ""


def test_expectations_developer_aware_keyword_route():
    """If the LLM didn't dispatch a developer action but mentions
    code/file/test in the reply, we still count that as developer-
    awareness — the routing brief allows 'investigate' phrasing to
    flow through as lookups or as conversational answers."""
    ok, _ = _evaluate_expectations(
        _StubPlan(reply="Sure — I can add a test for that file."),
        {"developer_aware": True},
    )
    assert ok is True


def test_expectations_developer_aware_silent_reply_is_noted():
    ok, notes = _evaluate_expectations(
        _StubPlan(reply="okay sounds good"),
        {"developer_aware": True},
    )
    # No code-keyword and no actions → noted (informational, not a hard fail
    # by current contract; pinned so a future tightening is intentional).
    assert "no dev signal" in notes


# ─── round_robin_scenarios ─────────────────────────────────────────────────


@pytest.fixture
def stub_planner(monkeypatch):
    """Replace `loki_planner.plan` with a deterministic stub so the
    round-robin matrix tests don't need a real LLM. The stub always
    returns the same shape; the LLM identity drives nothing — we're
    testing matrix assembly, not planner behaviour."""
    from src.api.loki_planner import LokiActionPlan

    def _fake_plan(*, user_prompt, llm, **_kw):
        # Realism: a real planner ALWAYS invokes the LLM, so pipe one
        # invoke through. This makes _FailLLM-shaped pool entries
        # surface as planner-call failures (matches production where
        # a 5xx mid-scenario raises). The stub then ignores the LLM's
        # output and returns a deterministic plan based on the prompt.
        llm.invoke(user_prompt)
        # Heuristic: developer-shaped prompts get a developer action;
        # build prompts get run_pipeline=True; everything else is chat.
        if "test" in user_prompt.lower() or "fix" in user_prompt.lower():
            return LokiActionPlan(
                reply="ok will add a test",
                actions=[{"agent": "developer", "task": user_prompt,
                          "skill": "develop"}],
            )
        if "build" in user_prompt.lower():
            return LokiActionPlan(
                reply="building",
                actions=[{"agent": "coder", "task": user_prompt}],
                run_pipeline=True,
            )
        return LokiActionPlan(reply="hello there")

    monkeypatch.setattr("src.api.loki_planner.plan", _fake_plan)
    return _fake_plan


def test_round_robin_returns_matrix_for_all_healthy(stub_pool, stub_planner):
    stub_pool["pool"] = {
        "cerebras": _OkLLM(),
        "mistral": _OkLLM(),
    }
    out = round_robin_scenarios()
    assert set(out["providers"]) == {"cerebras", "mistral"}
    assert out["scenarios"] == [s["name"] for s in DEFAULT_SCENARIOS]
    # Matrix has every (provider, scenario) cell.
    for p in out["providers"]:
        for s in out["scenarios"]:
            assert s in out["matrix"][p]
    # Each provider gets one ScenarioResult per scenario in the flat list.
    assert len(out["results"]) == len(out["providers"]) * len(DEFAULT_SCENARIOS)


def test_round_robin_skips_unhealthy_when_only_healthy_true(
    stub_pool, stub_planner,
):
    stub_pool["pool"] = {
        "cerebras": _OkLLM(),
        "deepseek": _FailLLM("402"),
    }
    out = round_robin_scenarios(only_healthy=True)
    assert out["providers"] == ["cerebras"]
    assert "deepseek" not in out["matrix"]


def test_round_robin_includes_unhealthy_when_only_healthy_false(
    stub_pool, stub_planner,
):
    """Operators sometimes WANT to see the failure shape across
    scenarios for a degraded provider (e.g. is it failing every
    scenario consistently, or only one shape?). only_healthy=False
    is that escape hatch — pin it works."""
    stub_pool["pool"] = {
        "cerebras": _OkLLM(),
        "broken": _FailLLM("synthetic"),
    }
    out = round_robin_scenarios(only_healthy=False)
    assert set(out["providers"]) == {"cerebras", "broken"}
    # All 'broken' cells should be ok=False with the error class on detail.
    broken_cells = out["matrix"]["broken"]
    for cell in broken_cells.values():
        assert cell.ok is False
        assert "RuntimeError" in cell.detail or "synthetic" in cell.detail


def test_round_robin_records_planner_exception_per_cell(stub_pool, monkeypatch):
    """When plan() itself raises (provider-side wire failure mid-run),
    the matrix records a clean failure for that cell rather than
    aborting the whole sweep — pin that contract so a single 5xx
    doesn't black-out the entire report."""
    stub_pool["pool"] = {"flaky": _OkLLM()}

    def _exploding_plan(**_kw):
        raise RuntimeError("planner kaboom")

    monkeypatch.setattr("src.api.loki_planner.plan", _exploding_plan)
    out = round_robin_scenarios()
    for cell in out["matrix"]["flaky"].values():
        assert cell.ok is False
        assert "RuntimeError" in cell.detail
        assert "kaboom" in cell.detail


def test_round_robin_empty_pool_returns_empty_shape(stub_pool):
    stub_pool["pool"] = {}
    out = round_robin_scenarios()
    assert out["providers"] == []
    assert out["matrix"] == {}
    assert out["results"] == []


# ─── Renderers ─────────────────────────────────────────────────────────────


def test_render_probe_table_markdown_handles_empty():
    out = render_probe_table([], fmt="markdown")
    assert "no providers configured" in out


def test_render_probe_table_markdown_basic():
    probes = [
        ProbeResult(name="cerebras", ok=True, latency_ms=500.0),
        ProbeResult(name="deepseek", ok=False, latency_ms=900.0,
                    detail="402 Insufficient Balance"),
    ]
    md = render_probe_table(probes, fmt="markdown")
    assert "| cerebras | ✅ ok |" in md
    assert "❌ fail" in md
    assert "1/2 providers healthy" in md


def test_render_probe_table_plain_does_not_use_markdown_pipes():
    probes = [ProbeResult(name="cerebras", ok=True, latency_ms=500.0)]
    out = render_probe_table(probes, fmt="plain")
    assert "|---" not in out
    assert "cerebras" in out


def test_render_matrix_handles_empty_providers():
    out = render_matrix_table(
        {"providers": [], "scenarios": [], "matrix": {},
         "results": [], "totals": {}},
        fmt="markdown",
    )
    assert "no healthy providers" in out


def test_render_matrix_markdown_includes_failure_detail_block(
    stub_pool, stub_planner,
):
    """If any cell failed, the markdown report should include a
    bullet list of failures with provider/scenario/detail. Without
    this, a glance at the matrix shows ⚠️ but the operator has to
    re-run with --json to see WHY."""
    stub_pool["pool"] = {"flaky": _OkLLM()}
    with patch(
        "src.api.loki_planner.plan",
        side_effect=RuntimeError("synthetic"),
    ):
        out = round_robin_scenarios()
    md = render_matrix_table(out, fmt="markdown")
    assert "**Failures:**" in md
    assert "synthetic" in md or "RuntimeError" in md


# ─── to_json ──────────────────────────────────────────────────────────────


def test_to_json_round_trips_through_stdlib():
    """The JSON output is the script's --json path; it has to be
    json.dumps-clean (no dataclasses leaking, no non-serialisable
    floats). Pin that."""
    probes = [ProbeResult(name="x", ok=True, latency_ms=1.0)]
    payload = to_json(probes=probes)
    blob = json.dumps(payload)
    parsed = json.loads(blob)
    assert parsed["probes"][0]["name"] == "x"
    assert parsed["probes"][0]["ok"] is True


def test_to_json_includes_round_robin_when_provided(stub_pool, stub_planner):
    stub_pool["pool"] = {"cerebras": _OkLLM()}
    rr = round_robin_scenarios()
    payload = to_json(probes=[], rr_result=rr)
    blob = json.dumps(payload)
    parsed = json.loads(blob)
    assert "round_robin" in parsed
    assert parsed["round_robin"]["providers"] == ["cerebras"]
    assert parsed["round_robin"]["totals"]["cerebras"] >= 0


# ─── Reflection stub restoration ───────────────────────────────────────────


def test_round_robin_restores_reflection_engine_after_run(
    stub_pool, stub_planner,
):
    """The previous version permanently overwrote
    `src.reflection.engine.analyze` and `format_reflections`. One
    `!health full` invocation would silently disable reflection
    analysis for every subsequent planner turn in the same runtime.

    Pin that originals are saved on entry and restored on exit, even
    on a clean run.
    """
    import src.reflection.engine as eng
    saved_analyze = eng.analyze
    saved_format = eng.format_reflections

    stub_pool["pool"] = {"cerebras": _OkLLM()}
    round_robin_scenarios()

    # After the run, the originals must be back in place.
    assert eng.analyze is saved_analyze, (
        "analyze() not restored — `!health full` would permanently "
        "break reflection analysis for the rest of the process"
    )
    assert eng.format_reflections is saved_format


def test_round_robin_restores_reflection_engine_on_exception(
    stub_pool, monkeypatch,
):
    """Restore-on-exception via the context-manager `finally`. If the
    planner stub raises mid-loop, originals must STILL be back."""
    import src.reflection.engine as eng
    saved_analyze = eng.analyze
    saved_format = eng.format_reflections

    stub_pool["pool"] = {"flaky": _OkLLM()}

    def _exploding(**_kw):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("src.api.loki_planner.plan", _exploding)
    # round_robin doesn't propagate per-cell exceptions — they go
    # into ScenarioResult. So this returns normally; the relevant
    # assertion is restoration.
    round_robin_scenarios()
    assert eng.analyze is saved_analyze
    assert eng.format_reflections is saved_format


def test_stubbed_reflections_thread_safe_under_concurrent_runs(
    stub_pool, stub_planner,
):
    """The stub mutates `src.reflection.engine.analyze` /
    `format_reflections` globally. Two concurrent
    `round_robin_scenarios` runs (e.g. two `!health full` chat
    commands across sessions) would otherwise interleave save/restore
    and leave the engine permanently stubbed — exactly the bug the
    fix tried to close, just behind a concurrency window.

    Pin: serialised via `_REFLECTION_STUB_LOCK`. After both threads
    complete, the engine is back to its original state.
    """
    import threading
    import src.reflection.engine as eng
    saved_analyze = eng.analyze
    saved_format = eng.format_reflections

    stub_pool["pool"] = {"cerebras": _OkLLM()}

    errors: List[BaseException] = []
    barrier = threading.Barrier(2)

    def _runner():
        try:
            barrier.wait(timeout=5)
            round_robin_scenarios()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_runner)
    t2 = threading.Thread(target=_runner)
    t1.start(); t2.start()
    t1.join(timeout=15); t2.join(timeout=15)

    assert not errors, f"runner threads raised: {errors}"
    # Both threads completed; reflection engine must be back to
    # original. Without the lock, the second thread's restore would
    # write the FIRST thread's stub back as "saved" → originals lost.
    assert eng.analyze is saved_analyze, (
        "concurrent round_robin_scenarios runs corrupted the "
        "reflection engine — `_REFLECTION_STUB_LOCK` should serialise "
        "the stub/restore window"
    )
    assert eng.format_reflections is saved_format


# ─── Markdown sanitisation ─────────────────────────────────────────────────


def test_render_probe_table_sanitises_pipe_in_detail():
    """Provider error text containing `|` must NOT break the markdown
    table layout. The sanitiser replaces with `／` so the table
    still parses; the original tail remains readable for debugging.
    """
    probes = [
        ProbeResult(
            name="hostile", ok=False, latency_ms=100.0,
            detail="500 | bad gateway | upstream timeout",
        ),
    ]
    md = render_probe_table(probes, fmt="markdown")
    # The cell separator | count for a 4-column row is exactly 5
    # (one before each cell plus one trailing). Without sanitisation
    # the bad_gateway row would have extra | from the detail, breaking
    # markdown rendering.
    rows = [line for line in md.splitlines() if line.startswith("|") and "hostile" in line]
    assert len(rows) == 1
    assert rows[0].count("|") == 5


def test_render_probe_table_sanitises_html_brackets():
    """Some chat clients render `<...>` as HTML. Replace `<`/`>` with
    safe lookalikes so a provider error containing markup can't be
    rendered as a tag."""
    probes = [
        ProbeResult(
            name="x", ok=False, latency_ms=100.0,
            detail="<script>alert(1)</script>",
        ),
    ]
    md = render_probe_table(probes, fmt="markdown")
    assert "<script>" not in md
    assert "</script>" not in md


def test_render_probe_table_sanitises_newlines():
    """A `\\n` in detail would drop the cell out of its row. Replace
    with space."""
    probes = [
        ProbeResult(
            name="x", ok=False, latency_ms=100.0,
            detail="line1\nline2\rline3",
        ),
    ]
    md = render_probe_table(probes, fmt="markdown")
    # Find the row with our provider; it must be a single line.
    matching = [
        line for line in md.splitlines()
        if line.startswith("|") and "x" in line and "line1" in line
    ]
    assert len(matching) == 1
    # Each replacement preserves the original tail, just with safe
    # whitespace.
    assert "line1 line2 line3" in matching[0]


# ─── Probe shutdown safety ─────────────────────────────────────────────────


def test_probe_pool_does_not_block_on_hung_provider(stub_pool):
    """A provider whose invoke() never returns must NOT hang the
    whole probe — the previous `with ThreadPoolExecutor` exit waited
    for ALL workers, defeating the per-provider timeout. Pin that
    `probe_pool` returns within a bounded window even when a worker
    is stuck.

    We use a very short timeout AND a hung provider to make the
    deadline behaviour observable in the test.
    """
    import threading
    import time as _time

    blocker = threading.Event()

    class _HangingLLM:
        def invoke(self, _prompt):
            # Block for longer than any reasonable test timeout.
            blocker.wait(timeout=60)
            return None

    stub_pool["pool"] = {
        "fast": _OkLLM(),
        "hung": _HangingLLM(),
    }
    t0 = _time.time()
    results = probe_pool(timeout_per_provider=0.5)
    elapsed = _time.time() - t0
    # Must return within ~2x timeout (the safety multiplier in the
    # implementation) plus generous overhead. Pre-fix this would
    # block until `blocker` was set (which we never do).
    assert elapsed < 5.0, f"probe_pool blocked on hung worker: {elapsed:.2f}s"
    # Both providers should be in the result (fast as ok, hung as
    # timeout-failure with explanatory detail).
    names = {r.name for r in results}
    assert names == {"fast", "hung"}
    hung_result = next(r for r in results if r.name == "hung")
    assert hung_result.ok is False
    assert "timeout" in hung_result.detail.lower()
    # Release the blocker so the leaked thread can finish (cosmetic;
    # the test passes either way because shutdown(wait=False) doesn't
    # hold us up).
    blocker.set()
