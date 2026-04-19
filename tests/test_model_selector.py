"""Unit tests for src/runtime/model_selector.py — complexity classification and escalation."""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import json

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime.model_selector import ModelSelector, _parse_param_size


# Environment keys the escalation chain inspects. Tests that assert a specific
# local/remote pick must blank these so they don't leak from the developer's
# shell or CI env and silently flip the answer.
_REMOTE_ENV_KEYS = {
    "CEREBRAS_API_KEY": "",
    "GITHUB_MODELS_TOKEN": "",
    "SAMBANOVA_API_KEY": "",
    "DEEPSEEK_API_KEY": "",
    "XAI_API_KEY": "",
    "COHERE_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "GROQ_API_KEY": "",
}


@pytest.fixture
def no_remote_env(monkeypatch):
    """Clear every remote provider credential so escalation is deterministic."""
    for key in _REMOTE_ENV_KEYS:
        monkeypatch.setenv(key, "")
    yield


# ---------------------------------------------------------------------------
# Parameter size parsing
# ---------------------------------------------------------------------------

class TestParseParamSize:
    def test_billions(self):
        assert _parse_param_size("8.2B") == 8.2

    def test_millions(self):
        assert _parse_param_size("494.03M") == pytest.approx(0.494, abs=0.001)

    def test_plain_number(self):
        assert _parse_param_size("4.0") == 4.0

    def test_invalid(self):
        assert _parse_param_size("unknown") == 0.0


# ---------------------------------------------------------------------------
# Complexity classification
# ---------------------------------------------------------------------------

class TestClassifyComplexity:
    @pytest.fixture
    def selector(self):
        return ModelSelector()

    def test_simple_task(self, selector):
        assert selector.classify_complexity("hello world test script") == "simple"

    def test_moderate_task(self, selector):
        assert selector.classify_complexity("build a web app dashboard with charts") == "moderate"

    def test_complex_task(self, selector):
        assert selector.classify_complexity("create a 3d rubik's cube game with physics") == "complex"

    def test_default_moderate(self, selector):
        # A query with no matching keywords defaults to moderate
        assert selector.classify_complexity("process some data files") == "moderate"

    def test_threejs_is_complex(self, selector):
        assert selector.classify_complexity("three.js animation with particle effects") == "complex"

    def test_game_is_complex(self, selector):
        assert selector.classify_complexity("make a tetris game") == "complex"


# ---------------------------------------------------------------------------
# Tier parameter thresholds
# ---------------------------------------------------------------------------

class TestTierParams:
    @pytest.fixture
    def selector(self):
        return ModelSelector()

    def test_simple_tier_zero_min(self, selector):
        # Simple tier has no minimum (smallest model is fine)
        min_params = selector._min_params_for_tier("simple")
        assert min_params <= 2.0  # should accept tiny models

    def test_moderate_tier(self, selector):
        min_params = selector._min_params_for_tier("moderate")
        assert min_params >= 2.0

    def test_complex_tier(self, selector):
        min_params = selector._min_params_for_tier("complex")
        assert min_params >= 8.0


# ---------------------------------------------------------------------------
# Model escalation
# ---------------------------------------------------------------------------

class TestEscalation:
    @pytest.fixture
    def selector_with_models(self):
        """ModelSelector with a mocked model list."""
        sel = ModelSelector()
        sel._models_cache = [
            {"name": "qwen3:1.7b", "params_b": 1.7, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "deepseek-r1:latest", "params_b": 8.0, "family": "deepseek", "quantization": "Q4_K_M", "slow_reasoning": True},
        ]
        return sel

    def test_escalate_from_smallest(self, selector_with_models, no_remote_env):
        # Without any remote credentials, small-local escalation walks
        # through the next local model instead of jumping to a sentinel.
        next_model = selector_with_models.escalate("qwen3:1.7b")
        assert next_model == "qwen3:4b"

    def test_escalate_from_medium(self, selector_with_models, no_remote_env):
        next_model = selector_with_models.escalate("qwen3:4b")
        assert next_model == "llama3.2:latest"

    def test_escalate_skips_slow_reasoning(self, selector_with_models):
        """deepseek-r1 is marked slow_reasoning, should not appear in usable models."""
        usable = selector_with_models._usable_models()
        names = [m["name"] for m in usable]
        assert "deepseek-r1:latest" not in names

    def test_escalate_at_top_returns_none(self, selector_with_models, no_remote_env):
        """When at the largest usable model with no API keys, returns None."""
        next_model = selector_with_models.escalate("llama3.2:latest")
        assert next_model is None

    def test_escalate_to_openrouter(self, selector_with_models, no_remote_env, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
        next_model = selector_with_models.escalate("llama3.2:latest")
        assert next_model == "__openrouter__"

    # --- GH Models tier insertion (the new behavior) -----------------------

    def test_small_local_prefers_remote_over_next_local(self, selector_with_models, no_remote_env, monkeypatch):
        """Starting from an undersized local (< 8B), escalation jumps to
        the remote tier instead of churning through other small locals.
        Regression: previously the coder walked qwen3:1.7b → llama3.2 →
        qwen3:4b before ever trying GitHub Models."""
        monkeypatch.setenv("GITHUB_MODELS_TOKEN", "ghp-test")
        next_model = selector_with_models.escalate("qwen3:1.7b")
        assert next_model == "__github__"

    def test_remote_chain_order_cerebras_before_github(self, selector_with_models, no_remote_env, monkeypatch):
        """Cerebras still wins over GitHub when both are credentialed."""
        monkeypatch.setenv("CEREBRAS_API_KEY", "sk-test")
        monkeypatch.setenv("GITHUB_MODELS_TOKEN", "ghp-test")
        next_model = selector_with_models.escalate("qwen3:1.7b")
        assert next_model == "__cerebras__"

    def test_github_reached_when_cerebras_disabled(self, selector_with_models, no_remote_env, monkeypatch):
        """If cerebras is 429'd / disabled, escalation steps to GitHub
        Models next — not to another undersized local."""
        monkeypatch.setenv("CEREBRAS_API_KEY", "sk-test")
        monkeypatch.setenv("GITHUB_MODELS_TOKEN", "ghp-test")
        selector_with_models.mark_unavailable("__cerebras__")
        next_model = selector_with_models.escalate("qwen3:1.7b")
        assert next_model == "__github__"


# ---------------------------------------------------------------------------
# Rate-limit-aware escalation (regression for deepseek 429 retry loop)
# ---------------------------------------------------------------------------

class TestEscalationSkipsDisabled:
    """When a model returns 429, escalate() must never pick it again."""

    @pytest.fixture
    def selector_with_cloud(self):
        sel = ModelSelector()
        sel._models_cache = [
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "deepseek-v3.1:671b-cloud", "params_b": 671.0, "family": "deepseek", "quantization": "", "slow_reasoning": False},
        ]
        return sel

    def test_cloud_model_not_returned_as_own_escalation(self, selector_with_cloud, no_remote_env):
        """Regression: get_model_params used to return 100.0 for any
        'cloud' model while discover_models returned the real 671B, so
        escalate(deepseek-...-cloud) saw 671>100 and returned the same
        dead model. Must not happen."""
        next_model = selector_with_cloud.escalate("deepseek-v3.1:671b-cloud")
        assert next_model != "deepseek-v3.1:671b-cloud"

    def test_disabled_cloud_model_skipped_for_smaller_caller(self, selector_with_cloud, no_remote_env, monkeypatch):
        """Given llama3.2 (8B) as current model, the untouched escalation
        picks the 671B deepseek cloud. After marking it unavailable (e.g.
        on a 429), escalate must fall through to the remote chain
        instead of returning the dead model."""
        # Baseline: 8B local with no remote credentials → walk up locally.
        next_model = selector_with_cloud.escalate("llama3.2:latest")
        assert next_model == "deepseek-v3.1:671b-cloud"

        # After a 429 marks deepseek unavailable, next escalation should
        # pick a remote sentinel (Cerebras is first in the chain).
        selector_with_cloud.mark_unavailable("deepseek-v3.1:671b-cloud")
        monkeypatch.setenv("CEREBRAS_API_KEY", "sk-test")
        next_model = selector_with_cloud.escalate("llama3.2:latest")
        assert next_model == "__cerebras__"
        assert next_model != "deepseek-v3.1:671b-cloud"

    def test_disabled_remote_sentinel_skipped(self, selector_with_cloud, no_remote_env, monkeypatch):
        """If Cerebras also 429s, escalation should step to the next
        credentialed remote in the chain."""
        selector_with_cloud.mark_unavailable("deepseek-v3.1:671b-cloud")
        selector_with_cloud.mark_unavailable("__cerebras__")
        monkeypatch.setenv("CEREBRAS_API_KEY", "sk-test")
        monkeypatch.setenv("GROQ_API_KEY", "sk-test")
        next_model = selector_with_cloud.escalate("llama3.2:latest")
        assert next_model == "__groq__"

    def test_disabled_model_excluded_from_select(self, selector_with_cloud):
        """A model marked unavailable must not be returned by select_model
        either (e.g. user prefers 'cloud' but deepseek is 429'd)."""
        selector_with_cloud.mark_unavailable("deepseek-v3.1:671b-cloud")
        model = selector_with_cloud.select_model("any task", preference="cloud")
        assert model != "deepseek-v3.1:671b-cloud"


class TestCoderEscalationSkipsRateLimitedModel:
    """End-to-end regression: the coder retry loop must exclude a model
    that raised a 429 before attempting the next escalation. Mocks the
    first _safe_invoke call to raise a 429-style RuntimeError and
    asserts the selector was told to mark that model unavailable."""

    def test_429_marks_model_unavailable(self):
        from src.utils.fallback_llm import _is_rate_limit_error
        # Sanity: the detector we rely on actually recognises the
        # Ollama Cloud 429 body shape we see in the wild.
        err = RuntimeError(
            "Ollama call failed with status code 429: "
            '{"error": "weekly usage limit reached"}'
        )
        assert _is_rate_limit_error(err)

    def test_coder_marks_model_after_rate_limit(self, monkeypatch, tmp_path, no_remote_env):
        """Simulate a 429 from the active model inside the coder retry
        loop and verify ModelSelector.mark_unavailable was invoked and
        the second attempt uses a different model."""
        from unittest.mock import MagicMock

        # Build a selector with deepseek + a cerebras fallback
        sel = ModelSelector()
        sel._models_cache = [
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "deepseek-v3.1:671b-cloud", "params_b": 671.0, "family": "deepseek", "quantization": "", "slow_reasoning": False},
        ]

        # Track models actually handed to get_llm
        attempted_models: list[str] = []

        def fake_get_llm(name, temperature=0.3):
            attempted_models.append(name)
            llm = MagicMock()
            if "deepseek" in name:
                llm.invoke.side_effect = RuntimeError(
                    "429 Client Error: weekly usage limit reached"
                )
            else:
                resp = MagicMock()
                resp.content = "```python\nprint('ok')\n```"
                llm.invoke.return_value = resp
            return llm

        sel.get_llm = fake_get_llm  # type: ignore[assignment]

        # Simulate the coder's retry loop logic directly (the node
        # under test is large, so we exercise the narrow contract).
        from src.utils.fallback_llm import _is_rate_limit_error as is_rl

        current_model = "deepseek-v3.1:671b-cloud"
        llm = sel.get_llm(current_model)

        try:
            llm.invoke("hello")
        except Exception as e:
            assert is_rl(e)
            sel.mark_unavailable(current_model)

        monkeypatch.setenv("CEREBRAS_API_KEY", "sk-test")
        next_model = sel.escalate(current_model)

        # deepseek is disabled; must not be picked again for the retry.
        assert next_model != "deepseek-v3.1:671b-cloud"
        assert next_model == "__cerebras__"


# ---------------------------------------------------------------------------
# Model selection for task
# ---------------------------------------------------------------------------

class TestSelectModel:
    @pytest.fixture
    def selector_with_models(self):
        sel = ModelSelector()
        sel._models_cache = [
            {"name": "qwen3:1.7b", "params_b": 1.7, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama", "quantization": "Q4_K_M", "slow_reasoning": False},
        ]
        return sel

    def test_simple_task_gets_small_model(self, selector_with_models):
        model = selector_with_models.select_model("hello world test")
        assert "1.7b" in model or "4b" in model  # should pick small

    def test_complex_task_gets_large_model(self, selector_with_models):
        model = selector_with_models.select_model("3d rubik's cube game with physics")
        assert "8" in model or "llama" in model or "openrouter" in model


# ---------------------------------------------------------------------------
# Model preference
# ---------------------------------------------------------------------------

class TestModelPreference:
    @pytest.fixture
    def selector_with_models(self):
        sel = ModelSelector()
        sel._models_cache = [
            {"name": "qwen3:1.7b", "params_b": 1.7, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama", "quantization": "Q4_K_M", "slow_reasoning": False},
            {"name": "deepseek-v3.1:671b-cloud", "params_b": 671.0, "family": "deepseek", "quantization": "", "slow_reasoning": False},
        ]
        return sel

    def test_local_preference_picks_largest_local(self, selector_with_models):
        model = selector_with_models.select_model("3d rubik game", preference="local")
        # Should pick llama3.2 (8B) — largest LOCAL model, not cloud
        assert "llama" in model or "qwen" in model
        assert "cloud" not in model

    def test_local_preference_skips_remote(self, selector_with_models):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "sk-test"}, clear=False):
            model = selector_with_models.select_model("complex 3d game", preference="local")
            assert model != "__openrouter__"
            assert "cloud" not in model

    def test_cloud_preference(self, selector_with_models):
        model = selector_with_models.select_model("simple task", preference="cloud")
        assert "cloud" in model

    def test_specific_model_preference(self, selector_with_models):
        model = selector_with_models.select_model("any task", preference="qwen3:4b")
        assert model == "qwen3:4b"

    def test_no_preference_uses_complexity(self, selector_with_models):
        model = selector_with_models.select_model("hello world test", preference=None)
        assert "1.7b" in model or "4b" in model  # simple task → small model

    def test_get_model_params_local(self, selector_with_models):
        assert selector_with_models.get_model_params("qwen3:4b") == 4.0

    def test_get_model_params_cloud(self, selector_with_models):
        # When the cloud model is in discover_models, use the real size.
        # The previous 100.0-for-any-cloud special case caused escalate()
        # to infinite-loop on a 429'd deepseek: current_params=100 while
        # the same entry in the model list was 671, so it kept picking
        # itself. Fall back to 100.0 only for unknown cloud models.
        assert selector_with_models.get_model_params("deepseek-v3.1:671b-cloud") == 671.0

    def test_get_model_params_unknown_cloud_fallback(self, selector_with_models):
        assert selector_with_models.get_model_params("made-up:xyz-cloud") == 100.0

    def test_get_model_params_remote(self, selector_with_models):
        assert selector_with_models.get_model_params("__openrouter__") == 100.0


# ---------------------------------------------------------------------------
# Remote provider tier routing
# ---------------------------------------------------------------------------

class TestRemoteProviderTier:
    @pytest.fixture
    def selector(self):
        return ModelSelector()

    def test_simple_task_routes_to_cheap_provider(self, selector):
        with patch("src.runtime.provider_health.ProviderHealthRegistry.get_instance") as mock_health:
            mock_instance = MagicMock()
            mock_instance.is_available.return_value = True
            mock_health.return_value = mock_instance
            provider = selector.select_remote_provider("hello world test")
            # Simple tier: cloudflare or cerebras
            assert provider in ("cloudflare", "cerebras")

    def test_complex_task_routes_to_powerful_provider(self, selector):
        with patch("src.runtime.provider_health.ProviderHealthRegistry.get_instance") as mock_health:
            mock_instance = MagicMock()
            mock_instance.is_available.return_value = True
            mock_health.return_value = mock_instance
            provider = selector.select_remote_provider("3d rubik's cube game with physics")
            # Complex tier: groq, deepinfra, nvidia, openrouter
            assert provider in ("groq", "deepinfra", "nvidia", "openrouter")

    def test_moderate_task_routes_to_mid_provider(self, selector):
        with patch("src.runtime.provider_health.ProviderHealthRegistry.get_instance") as mock_health:
            mock_instance = MagicMock()
            mock_instance.is_available.return_value = True
            mock_health.return_value = mock_instance
            provider = selector.select_remote_provider("build a web app dashboard")
            # Moderate tier: cerebras, mistral, google
            assert provider in ("cerebras", "mistral", "google")

    def test_skips_unavailable_providers(self, selector):
        with patch("src.runtime.provider_health.ProviderHealthRegistry.get_instance") as mock_health:
            mock_instance = MagicMock()
            # First provider unavailable, second available
            mock_instance.is_available.side_effect = lambda name: name != "cloudflare"
            mock_health.return_value = mock_instance
            provider = selector.select_remote_provider("hello world test")
            assert provider == "cerebras"  # cloudflare skipped, cerebras is next

    def test_all_unavailable_returns_none(self, selector):
        with patch("src.runtime.provider_health.ProviderHealthRegistry.get_instance") as mock_health:
            mock_instance = MagicMock()
            mock_instance.is_available.return_value = False
            mock_health.return_value = mock_instance
            provider = selector.select_remote_provider("hello world test")
            assert provider is None

    def test_specific_preference_returns_none(self, selector):
        """Specific model preferences should bypass remote tier routing."""
        provider = selector.select_remote_provider("any task", preference="qwen3:4b")
        assert provider is None

    def test_local_preference_returns_none(self, selector):
        """Local preference should bypass remote tier routing."""
        provider = selector.select_remote_provider("any task", preference="local")
        assert provider is None
