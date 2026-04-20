"""Regression test for iterative-refinement tier bump.

Context: conv4 E2E (2026-04-19, /tmp/loki-conv4.log) — T2 fix turn routed
to qwen3:1.7b because the prompt classified as "simple" (contains "test"/
"fix"-style keywords). The tool-mode gate in coder._should_use_tool_mode
requires ~3B params to reliably emit valid SEARCH/REPLACE JSON, so the
surgical edit path was silently skipped and the coder fell through to a
non-surgical rewrite that dropped prior fixes.

Option A fix: when iterative_refinement=True is passed to
ModelSelector.select_model, bump any "simple" classification up to
"moderate" (min 3.0B) so the selected model can carry the tool-mode
contract.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.runtime.model_selector import ModelSelector


_REMOTE_ENV_KEYS = [
    "CEREBRAS_API_KEY",
    "GITHUB_MODELS_TOKEN",
    "SAMBANOVA_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "COHERE_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
]


@pytest.fixture
def no_remote_env(monkeypatch):
    for key in _REMOTE_ENV_KEYS:
        monkeypatch.setenv(key, "")
    yield


@pytest.fixture
def selector_with_models():
    sel = ModelSelector()
    sel._models_cache = [
        {"name": "qwen3:1.7b",      "params_b": 1.7, "family": "qwen3",  "quantization": "Q4_K_M", "slow_reasoning": False},
        {"name": "qwen3:4b",        "params_b": 4.0, "family": "qwen3",  "quantization": "Q4_K_M", "slow_reasoning": False},
        {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama",  "quantization": "Q4_K_M", "slow_reasoning": False},
    ]
    return sel


# Prompts that classify as "simple" but would come in on a fix turn when
# the user is iterating on a prior build. These are the cases that used
# to silently block tool mode.
SIMPLE_FIX_PROMPTS = [
    "I tested the preview and it shows raw text. Please fix the typeset call.",
    "hello, the test is showing a regression on load",
    "the example in the demo script is off-by-one",
]


class TestIterativeRefinementTierBump:
    def test_simple_task_normally_picks_small_model(self, selector_with_models, no_remote_env):
        """Baseline: without the flag, simple prompts still pick <3B models."""
        model = selector_with_models.select_model(SIMPLE_FIX_PROMPTS[0])
        params = selector_with_models.get_model_params(model)
        assert params < 3.0, f"expected sub-3B for simple task, got {model} ({params}B)"

    @pytest.mark.parametrize("prompt", SIMPLE_FIX_PROMPTS)
    def test_iterative_refinement_bumps_to_tool_mode_capable(
        self, selector_with_models, no_remote_env, prompt
    ):
        """Regression: iterative_refinement=True must bump the floor to
        3.0B so tool mode is not silently skipped on conversational fix
        turns. This is the conv4 T2 failure mode."""
        model = selector_with_models.select_model(
            prompt, iterative_refinement=True
        )
        params = selector_with_models.get_model_params(model)
        assert params >= 3.0, (
            f"iterative_refinement=True must pick a tool-mode-capable "
            f"model (≥3.0B), got {model} ({params}B)"
        )

    def test_moderate_task_unaffected(self, selector_with_models, no_remote_env):
        """The bump only applies to the simple tier. Moderate-classified
        prompts keep their usual selection whether the flag is set or
        not."""
        prompt = "build a web app dashboard with charts"
        without_flag = selector_with_models.select_model(prompt)
        with_flag = selector_with_models.select_model(
            prompt, iterative_refinement=True
        )
        assert without_flag == with_flag

    def test_complex_task_unaffected(self, selector_with_models, no_remote_env):
        """Complex-classified prompts already exceed the 3B floor, so the
        flag is a no-op for them."""
        prompt = "3d rubik's cube game with physics"
        without_flag = selector_with_models.select_model(prompt)
        with_flag = selector_with_models.select_model(
            prompt, iterative_refinement=True
        )
        assert without_flag == with_flag

    def test_specific_preference_still_wins_over_flag(
        self, selector_with_models, no_remote_env
    ):
        """A specific model name in ``preference`` bypasses tier logic
        entirely — iterative_refinement must not override an explicit
        user choice."""
        model = selector_with_models.select_model(
            "hello world test",
            preference="qwen3:1.7b",
            iterative_refinement=True,
        )
        assert model == "qwen3:1.7b"
