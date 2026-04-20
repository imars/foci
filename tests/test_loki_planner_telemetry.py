"""Tests locking in the per-call latency telemetry emission from
``loki_planner.plan()``.

Motivation: PR #366 proposes three mechanisms for delivering Loki's
voice don't-list. The tradeoff between them pivots on whether the
added latency of a post-hoc critic pass is acceptable, and we had no
existing timing instrumentation to answer that with data. See
docs/design/loki_voice_critique_vs_fewshot.md (Q1).

These are shape-only assertions — we never assert on *specific*
millisecond numbers because they're machine-dependent. We assert that
a ``planner_timing`` signal gets emitted and that the captured fields
(voice name, streamed flag, token approximation, and both durations)
are present and plausibly typed. If a future refactor drops the
emission, these tests fail loud.
"""
import pytest


class _StubResponse:
    def __init__(self, text: str):
        self.content = text
        self.usage_metadata = {}


class _CapturingLLM:
    model_name = "test"

    def __init__(self, reply_json: str = '{"reply": "hi"}'):
        self._reply = reply_json
        self.last_prompt: str = ""

    def invoke(self, prompt):
        self.last_prompt = prompt
        return _StubResponse(self._reply)


@pytest.fixture(autouse=True)
def _clear_persona_cache():
    from src.api import loki_planner as lp
    lp._persona_cache.clear()
    yield
    lp._persona_cache.clear()


def _run_and_capture_signals(voice=None):
    """Run plan() once and return the list of emitted AgentSignals."""
    from src.api import loki_planner as lp
    from src.runtime.signal_bus import get_signal_bus
    bus = get_signal_bus()
    before = len(bus.get_signals())
    llm = _CapturingLLM()
    plan_obj = lp.plan(
        user_prompt="hi", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=llm, voice=voice,
    )
    after_signals = bus.get_signals()[before:]
    return plan_obj, after_signals


def test_planner_emits_timing_signal_per_call():
    """A successful plan() call must produce exactly one
    ``planner_timing`` signal on the SignalBus."""
    _plan, signals = _run_and_capture_signals(voice=None)
    timing = [s for s in signals if s.signal_type == "planner_timing"]
    assert len(timing) == 1, (
        f"expected 1 planner_timing signal, got {len(timing)}: "
        f"{[s.signal_type for s in signals]}"
    )


def test_timing_signal_carries_expected_context_fields():
    """The signal's ``context`` dict is the machine-readable payload —
    downstream consumers (analyst, dashboard) slice on these fields, so
    the shape is load-bearing."""
    _plan, signals = _run_and_capture_signals(voice=None)
    timing = next(s for s in signals if s.signal_type == "planner_timing")
    ctx = timing.context
    for key in (
        "total_plan_ms", "llm_call_ms", "voice",
        "streamed", "prompt_tokens_approx",
    ):
        assert key in ctx, f"timing signal context missing {key!r}: {ctx}"
    assert isinstance(ctx["total_plan_ms"], (int, float))
    assert isinstance(ctx["llm_call_ms"], (int, float))
    # Both durations are measurable wall-clock; they're non-negative
    # and total_plan_ms >= llm_call_ms (total wraps the LLM call).
    assert ctx["total_plan_ms"] >= 0
    assert ctx["llm_call_ms"] >= 0
    assert ctx["total_plan_ms"] >= ctx["llm_call_ms"]
    assert ctx["voice"] == "none"
    assert ctx["streamed"] is False
    assert isinstance(ctx["prompt_tokens_approx"], int)
    assert ctx["prompt_tokens_approx"] > 0


def test_timing_signal_voice_field_reflects_caller_choice():
    """The ``voice`` slice is how we'll answer the design-doc Q1 —
    persona-injection on vs. off. It must reflect whatever the caller
    passed in."""
    from src.api import loki_planner as lp
    # Skip real voice load by monkeypatching to a no-op block.
    lp._persona_cache.clear()
    original = lp._load_voice_persona
    lp._load_voice_persona = lambda name="loki": ""
    try:
        _plan, signals = _run_and_capture_signals(voice="loki")
    finally:
        lp._load_voice_persona = original
    timing = next(s for s in signals if s.signal_type == "planner_timing")
    assert timing.context["voice"] == "loki"


def test_timing_also_emits_on_llm_failure():
    """An exception from the LLM call must not suppress the timing
    signal — we still want to know how long the failed turn took,
    otherwise dashboards under-count total latency."""
    from src.api import loki_planner as lp
    from src.runtime.signal_bus import get_signal_bus

    class _BoomLLM:
        model_name = "test"

        def invoke(self, prompt):
            raise RuntimeError("simulated provider failure")

    bus = get_signal_bus()
    before = len(bus.get_signals())
    lp.plan(
        user_prompt="hi", conversation_history=[], notes=[],
        deferred=[], proactivity=1, llm=_BoomLLM(), voice=None,
    )
    after = bus.get_signals()[before:]
    assert any(s.signal_type == "planner_timing" for s in after), (
        "planner_timing signal missing on failure path — latency "
        "telemetry must be unconditional"
    )


def test_timing_emitted_exactly_once_on_parse_failure():
    """Regression: if _parse_plan / _stamp raises inside the success
    path, the inner try/finally fires _emit_timing and the exception
    propagates to the outer except — which also has a try/finally.
    Without an idempotency guard that path double-emits. Lock it to
    exactly one signal per call."""
    from src.api import loki_planner as lp
    from src.runtime.signal_bus import get_signal_bus

    def _boom(_text):
        raise RuntimeError("simulated parse failure")

    bus = get_signal_bus()
    before = len(bus.get_signals())
    llm = _CapturingLLM()
    original = lp._parse_plan
    lp._parse_plan = _boom
    try:
        lp.plan(
            user_prompt="hi", conversation_history=[], notes=[],
            deferred=[], proactivity=1, llm=llm, voice=None,
        )
    finally:
        lp._parse_plan = original
    after = bus.get_signals()[before:]
    timing = [s for s in after if s.signal_type == "planner_timing"]
    assert len(timing) == 1, (
        f"expected exactly 1 planner_timing on parse failure, "
        f"got {len(timing)}"
    )


def test_timing_log_line_printed(capsys):
    """A one-line greppable log is the dev-loop affordance. Assert the
    prefix appears on stdout so `grep '[Loki Planner] total='` works."""
    _run_and_capture_signals(voice=None)
    out = capsys.readouterr().out
    assert "[Loki Planner] total=" in out
    assert "llm=" in out
    assert "voice=none" in out
    assert "streamed=False" in out


def test_accumulator_records_call_in_memory():
    """The analogous ``accumulate_planner_timing`` mirrors
    ``accumulate_token_usage`` — StatusLine / analyst read
    SimpleMemory.planner_timing to summarise latency over the session."""
    from src.memory.simple_memory import get_memory
    mem = get_memory()
    mem.set("planner_timing", {})
    _run_and_capture_signals(voice=None)
    stats = mem.get("planner_timing", {}) or {}
    assert stats.get("calls") == 1, (
        f"accumulator didn't increment calls: {stats}"
    )
    assert "avg_total_ms" in stats
    assert "avg_llm_ms" in stats
    assert stats.get("last_voice") == "none"
