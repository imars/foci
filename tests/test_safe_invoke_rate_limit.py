"""Regression test for the safe_invoke rate-limit hook.

Every agent routes LLM calls through src.utils.llm_utils.safe_invoke.
When an invoke raises a 429 / weekly-quota error, safe_invoke must
notify the ModelSelector singleton so the rest of the session stops
picking that model — without any per-agent wiring. This is the "all
agents should inherit it" contract behind PR #302 follow-up.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime import model_selector as _ms
from src.runtime.model_selector import ModelSelector
from src.utils.llm_utils import _resolve_model_name, safe_invoke


@pytest.fixture
def fresh_selector(monkeypatch):
    """Install a fresh ModelSelector as the module singleton."""
    sel = ModelSelector()
    sel._models_cache = [
        {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
        {"name": "deepseek-v3.1:671b-cloud", "params_b": 671.0, "family": "deepseek", "quantization": "", "slow_reasoning": False},
    ]
    monkeypatch.setattr(_ms, "_instance", sel)
    return sel


class TestResolveModelName:
    def test_model_attr(self):
        llm = MagicMock(spec=["model", "invoke"])
        llm.model = "deepseek-v3.1:671b-cloud"
        assert _resolve_model_name(llm) == "deepseek-v3.1:671b-cloud"

    def test_model_name_attr(self):
        llm = MagicMock(spec=["model_name", "invoke"])
        llm.model_name = "llama-3.3-70b-versatile"
        assert _resolve_model_name(llm) == "llama-3.3-70b-versatile"

    def test_chain_wraps_llm(self):
        inner = MagicMock(spec=["model"])
        inner.model = "qwen3:4b"
        chain = MagicMock(spec=["llm", "invoke"])
        chain.llm = inner
        assert _resolve_model_name(chain) == "qwen3:4b"

    def test_unknown_returns_empty(self):
        llm = MagicMock(spec=["invoke"])
        assert _resolve_model_name(llm) == ""


class TestSafeInvokeRateLimitHook:
    def test_rate_limit_marks_model_unavailable(self, fresh_selector):
        """A 429 from the underlying LLM must call mark_unavailable on
        the selector singleton and re-raise the original exception."""
        llm = MagicMock(spec=["model", "invoke"])
        llm.model = "deepseek-v3.1:671b-cloud"
        llm.invoke.side_effect = RuntimeError(
            "429 Client Error: weekly usage limit reached"
        )

        assert fresh_selector.is_model_available("deepseek-v3.1:671b-cloud")

        with pytest.raises(RuntimeError, match="429"):
            safe_invoke(llm, "hi", timeout_seconds=5)

        assert not fresh_selector.is_model_available("deepseek-v3.1:671b-cloud")

    def test_non_rate_limit_error_does_not_mark(self, fresh_selector):
        """Generic errors (network blips, parse failures) should NOT
        mark the model unavailable — only rate-limit signatures."""
        llm = MagicMock(spec=["model", "invoke"])
        llm.model = "qwen3:4b"
        llm.invoke.side_effect = RuntimeError("connection reset by peer")

        with pytest.raises(RuntimeError):
            safe_invoke(llm, "hi", timeout_seconds=5)

        assert fresh_selector.is_model_available("qwen3:4b")

    def test_timeout_does_not_mark(self, fresh_selector):
        """Timeouts are not rate limits — they shouldn't disable the
        model (it may just be a slow-cold cloud request)."""
        import time

        llm = MagicMock(spec=["model", "invoke"])
        llm.model = "deepseek-v3.1:671b-cloud"
        llm.invoke.side_effect = lambda _: time.sleep(2)

        with pytest.raises(TimeoutError):
            safe_invoke(llm, "hi", timeout_seconds=1)

        assert fresh_selector.is_model_available("deepseek-v3.1:671b-cloud")

    def test_no_selector_singleton_is_silent(self, monkeypatch):
        """When no ModelSelector has been constructed (e.g. light CLI
        contexts), the hook must silently no-op — never raise."""
        monkeypatch.setattr(_ms, "_instance", None)

        llm = MagicMock(spec=["model", "invoke"])
        llm.model = "deepseek-v3.1:671b-cloud"
        llm.invoke.side_effect = RuntimeError("HTTP 429 too many requests")

        with pytest.raises(RuntimeError):
            safe_invoke(llm, "hi", timeout_seconds=5)

        # And importantly: no singleton was constructed as a side effect.
        assert _ms._instance is None

    def test_unknown_model_name_is_silent(self, fresh_selector):
        """An LLM with no discoverable model attr shouldn't blow up the
        hook; it just can't record which model failed."""
        llm = MagicMock(spec=["invoke"])
        llm.invoke.side_effect = RuntimeError("quota exceeded")

        with pytest.raises(RuntimeError):
            safe_invoke(llm, "hi", timeout_seconds=5)

        # Nothing was marked — mark_unavailable only fires with a name.
        assert fresh_selector._disabled_models == set()

    def test_hook_fires_for_any_agent(self, fresh_selector):
        """Central contract: this runs inside safe_invoke, not inside
        the coder — so any agent that routes through safe_invoke gets
        rate-limit awareness automatically."""
        # Simulate an agent (non-coder) that just has an llm reference.
        agent_llm = MagicMock(spec=["model", "invoke"])
        agent_llm.model = "deepseek-v3.1:671b-cloud"
        agent_llm.invoke.side_effect = RuntimeError(
            "Too Many Requests: rate limit exceeded"
        )

        with pytest.raises(RuntimeError):
            safe_invoke(agent_llm, "anything", timeout_seconds=5)

        # Next escalation call — from any agent — will now skip deepseek.
        assert fresh_selector.escalate("qwen3:4b") != "deepseek-v3.1:671b-cloud"
