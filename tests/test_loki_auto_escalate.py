"""Tests for Phase 5b auto-escalation (mid-plan LLM swap on context pressure).

Covers:
  * find_llm_for_context: scans the pool and returns the smallest-context
    LLM that fits, None when nothing fits, exclude_model honored
  * _emit_model_escalated_signal: emits the right shape, fails safely
  * In-loop swap: when get_larger_llm returns a fitting LLM, the planner
    rebinds and uses it for the actual call
  * Fallback: when get_larger_llm returns None, the Phase 5 context_pressure
    signal still fires (no regression)
"""
from unittest.mock import patch

import pytest


# ── find_llm_for_context ────────────────────────────────────────────────────

class _FakeLLM:
    def __init__(self, model: str):
        self.model = model
        self.invoked_with = None

    def invoke(self, prompt):
        class _Resp:
            content = (
                '{"reply":"ok","actions":[],"run_pipeline":false,'
                '"lookups":[],"todos":[]}'
            )
        self.invoked_with = prompt
        return _Resp()


class TestFindLlmForContext:
    def test_picks_smallest_window_that_fits(self, monkeypatch):
        from src.runtime import llm_provider as lp
        # Mix: 32K, 128K, 1M context windows.
        fake_pool = {
            "small":  _FakeLLM("qwen3:4b"),                # 32K
            "medium": _FakeLLM("llama-3.3-70b-versatile"),  # 128K
            "large":  _FakeLLM("openai/gpt-4.1"),           # 1M
        }
        monkeypatch.setattr(lp, "_get_provider_pool", lambda: fake_pool)
        # Need 100K — should pick 128K, NOT 1M (cost-conscious).
        chosen = lp.find_llm_for_context(100_000)
        assert chosen is not None
        assert chosen.model == "llama-3.3-70b-versatile"

    def test_returns_none_when_nothing_fits(self, monkeypatch):
        from src.runtime import llm_provider as lp
        fake_pool = {"only_small": _FakeLLM("qwen3:4b")}  # 32K
        monkeypatch.setattr(lp, "_get_provider_pool", lambda: fake_pool)
        assert lp.find_llm_for_context(500_000) is None

    def test_exclude_model_skipped(self, monkeypatch):
        from src.runtime import llm_provider as lp
        fake_pool = {
            "a": _FakeLLM("openai/gpt-4.1"),         # 1M
            "b": _FakeLLM("claude-sonnet-4"),        # 200K
        }
        monkeypatch.setattr(lp, "_get_provider_pool", lambda: fake_pool)
        # Need 150K. Without exclusion would pick claude (200K, smaller).
        # Excluding it should pick GPT-4.1.
        chosen = lp.find_llm_for_context(150_000, exclude_model="claude-sonnet-4")
        assert chosen is not None
        assert chosen.model == "openai/gpt-4.1"

    def test_empty_pool_returns_none(self, monkeypatch):
        from src.runtime import llm_provider as lp
        monkeypatch.setattr(lp, "_get_provider_pool", lambda: {})
        assert lp.find_llm_for_context(10_000) is None


# ── _emit_model_escalated_signal ────────────────────────────────────────────

class TestModelEscalatedSignal:
    def test_emit_does_not_raise(self):
        from src.api.loki_planner import _emit_model_escalated_signal
        _emit_model_escalated_signal(
            from_model="qwen3:4b", to_model="llama-3.3-70b-versatile",
            from_context=32768, to_context=128000, prompt_tokens=40000,
        )

    def test_emit_swallows_bus_failure(self, monkeypatch):
        from src.api import loki_planner as lp

        def _boom():
            raise RuntimeError("simulated bus failure")
        monkeypatch.setattr("src.runtime.signal_bus.get_signal_bus", _boom)
        # Must not raise.
        lp._emit_model_escalated_signal(
            from_model="x", to_model="y",
            from_context=1, to_context=2, prompt_tokens=1)


# ── In-loop swap ────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, text): self.content = text


class _PressureLLM:
    """Small-context LLM that should trigger escalation. Returns a final
    reply on first call so the loop exits cleanly after one round."""
    model = "qwen3:4b"  # 32K context per the registry

    def __init__(self):
        self.invoked = False

    def invoke(self, prompt):
        self.invoked = True
        return _Resp(
            '{"reply":"ok","actions":[],"run_pipeline":false,'
            '"lookups":[],"todos":[]}'
        )


class _LargeLLM:
    """Large-context LLM the callback returns. Tracks invocations so the
    test can assert the loop swapped to it."""
    model = "openai/gpt-4.1"  # 1M context

    def __init__(self):
        self.invoked = False

    def invoke(self, prompt):
        self.invoked = True
        return _Resp(
            '{"reply":"answer","actions":[],"run_pipeline":false,'
            '"lookups":[],"todos":[]}'
        )


def test_in_loop_swap_when_budget_exceeded(monkeypatch):
    """Force a context-pressure scenario: a tiny-context active LLM and
    a giant prompt. The callback returns a larger LLM; the planner must
    swap and invoke the new LLM, not the original."""
    from src.api import loki_planner as lp

    small = _PressureLLM()
    large = _LargeLLM()
    swap_calls = []

    def _get_larger(min_tokens, exclude_model):
        swap_calls.append((min_tokens, exclude_model))
        return large

    # Build a huge user prompt so prompt_tokens_approx easily exceeds
    # qwen3:4b's 32K window after the system prompt + persona.
    huge_prompt = "x " * 50_000  # ~100K chars → ~25K tokens user side alone

    plan_obj = lp.plan(
        user_prompt=huge_prompt,
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=small,
        get_larger_llm=_get_larger,
    )
    assert swap_calls, "expected get_larger_llm to be invoked"
    min_tokens, excluded = swap_calls[0]
    assert min_tokens > 0
    assert excluded == "qwen3:4b"
    # The large LLM was invoked, the small one was NOT.
    assert large.invoked is True
    assert small.invoked is False
    # And the plan returned successfully (parsed the large LLM's output).
    assert plan_obj.reply == "answer"


def test_no_swap_when_budget_fits(monkeypatch):
    """Counter-test: a normal-size prompt with the same small-context
    LLM. Should NOT trigger the escalation callback."""
    from src.api import loki_planner as lp

    small = _PressureLLM()
    swap_calls = []

    def _get_larger(min_tokens, exclude_model):
        swap_calls.append((min_tokens, exclude_model))
        return None

    lp.plan(
        user_prompt="hi loki",
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=small,
        get_larger_llm=_get_larger,
    )
    assert swap_calls == [], (
        f"expected NO escalation for a tiny prompt, got: {swap_calls}")
    assert small.invoked is True


def test_fallback_to_pressure_signal_when_no_swap_available(monkeypatch):
    """When get_larger_llm returns None (no larger model available),
    the planner falls back to emitting a context_pressure signal —
    Phase 5 behaviour preserved."""
    from src.api import loki_planner as lp

    small = _PressureLLM()
    pressure_emits = []

    def _capture(*, model_name, prompt_tokens, context_window, severity="low"):
        pressure_emits.append({
            "model": model_name, "tokens": prompt_tokens,
            "ctx": context_window, "severity": severity,
        })

    monkeypatch.setattr(
        lp, "_emit_context_pressure_signal", _capture)

    huge_prompt = "x " * 50_000

    lp.plan(
        user_prompt=huge_prompt,
        conversation_history=[], notes=[], deferred=[],
        proactivity=1,
        llm=small,
        get_larger_llm=lambda *a, **kw: None,  # no larger LLM available
    )
    assert pressure_emits, "expected context_pressure signal as fallback"
    assert pressure_emits[0]["model"] == "qwen3:4b"
    assert pressure_emits[0]["severity"] in ("medium", "high")
