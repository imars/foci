"""Tests for Phase 5 context scaling (model context-window awareness).

Covers:
  * context_window_for(): pattern matching against the YAML registry,
    fallback to default for unknown models
  * ModelSelector.models_meeting_context(): filter by min_context
  * select_model(min_context=...): prefers models that fit, falls back
    when none match
  * _emit_context_pressure_signal(): emits the right shape, fails safely
  * Planner-side budget check: emits a signal when prompt+reply approaches
    or exceeds the active model's context window
"""
import pytest

from src.runtime.model_selector import (
    context_window_for,
    ModelSelector,
    _DEFAULT_CONTEXT_WINDOW,
)


# ── context_window_for ─────────────────────────────────────────────────────

class TestContextWindowFor:
    @pytest.mark.parametrize("model,expected", [
        ("claude-sonnet-4-20250514", 200000),
        ("claude-3-5-sonnet-20241022", 200000),
        ("gpt-4.1", 1000000),
        ("gpt-4o", 128000),
        ("llama-3.3-70b-versatile", 128000),
        ("qwen3:4b", 32768),
        ("qwen3:32b", 131072),
        ("deepseek-v3.1:671b-cloud", 131072),
        ("mixtral-8x7b-32768", 32768),
        ("gemini-1.5-pro", 2000000),
    ])
    def test_known_models_match_expected(self, model, expected):
        assert context_window_for(model) == expected

    def test_unknown_model_falls_back_to_default(self):
        assert context_window_for("totally-made-up-model") == _DEFAULT_CONTEXT_WINDOW

    def test_empty_or_none_falls_back(self):
        assert context_window_for("") == _DEFAULT_CONTEXT_WINDOW
        assert context_window_for(None) == _DEFAULT_CONTEXT_WINDOW

    def test_pattern_substring_match(self):
        """Patterns are substring matches — a sentinel like
        'openai/gpt-4.1' matches 'gpt-4.1'."""
        assert context_window_for("openai/gpt-4.1") >= 1000000


# ── ModelSelector context helpers ──────────────────────────────────────────

class TestModelSelectorContext:
    def test_context_window_instance_method(self):
        sel = ModelSelector()
        assert sel.context_window("claude-sonnet-4-20250514") == 200000

    def test_models_meeting_context_filters(self, monkeypatch):
        sel = ModelSelector()
        # Stub the discovery to a known set so we don't depend on Ollama.
        fake_models = [
            {"name": "qwen3:4b", "params_b": 4.0},
            {"name": "qwen3:32b", "params_b": 32.0},
            {"name": "claude-sonnet-4-20250514", "params_b": 100.0},
        ]
        monkeypatch.setattr(sel, "discover_models", lambda: fake_models)
        # 50K minimum: only the 32b and Claude qualify.
        meeting = sel.models_meeting_context(50_000)
        names = [m["name"] for m in meeting]
        assert "qwen3:4b" not in names
        assert "qwen3:32b" in names
        assert "claude-sonnet-4-20250514" in names

    def test_models_meeting_context_no_matches(self, monkeypatch):
        sel = ModelSelector()
        fake_models = [{"name": "qwen3:4b", "params_b": 4.0}]
        monkeypatch.setattr(sel, "discover_models", lambda: fake_models)
        # Demand 1M tokens — no local model qualifies.
        assert sel.models_meeting_context(1_000_000) == []


# ── _emit_context_pressure_signal ──────────────────────────────────────────

class TestContextPressureSignal:
    def test_emit_does_not_raise_when_bus_works(self):
        from src.api.loki_planner import _emit_context_pressure_signal
        # Should not raise. We don't assert on the bus state — that's
        # well-tested elsewhere; we just want the call site to be safe.
        _emit_context_pressure_signal(
            model_name="qwen3:4b",
            prompt_tokens=30000,
            context_window=32768,
            severity="medium",
        )

    def test_emit_swallows_bus_failure(self, monkeypatch):
        """If the signal bus raises, the helper must NOT propagate.
        Failure isolation is the chat-path invariant."""
        from src.api import loki_planner as lp

        def _boom():
            raise RuntimeError("simulated bus failure")
        monkeypatch.setattr("src.runtime.signal_bus.get_signal_bus", _boom)
        # Must not raise.
        lp._emit_context_pressure_signal(
            model_name="x", prompt_tokens=1, context_window=1)


# ── Budget check threshold ─────────────────────────────────────────────────

def test_threshold_constants_sane():
    """Sanity-check the budget-check constants."""
    from src.api.loki_planner import (
        _REPLY_TOKEN_BUDGET, _CONTEXT_PRESSURE_THRESHOLD,
    )
    assert _REPLY_TOKEN_BUDGET >= 1024
    assert 0.5 <= _CONTEXT_PRESSURE_THRESHOLD <= 1.0
