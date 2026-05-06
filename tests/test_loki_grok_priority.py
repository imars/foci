"""Tests for Grok 4.3 prioritization (2026-05-05).

Pins:
  * priority_xai lists grok-4.3 first
  * _REMOTE_ESCALATION_CHAIN: __xai__ is the first entry
  * _REMOTE_SENTINEL_SPECS["__xai__"] uses grok-4.3
  * llm_provider _REMOTE_PROVIDERS xai default = grok-4.3
  * Context window registry: grok-4.x → 256K, grok-3 → 131K, generic
    grok fallback → 128K (grok-2 etc.)

These pins protect the prioritization from accidental regressions
during model_priority.yaml or llm_provider tuning.
"""
from pathlib import Path

import pytest
import yaml


# ── priority_xai (config/model_priority.yaml) ──────────────────────────────

def test_priority_xai_grok43_first():
    cfg_path = Path("config/model_priority.yaml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    xai_list = cfg.get("priority_xai") or []
    assert xai_list, "priority_xai missing from model_priority.yaml"
    assert xai_list[0] == "grok-4.3", (
        f"priority_xai[0] should be grok-4.3 (post 2026-05-05 release), "
        f"got {xai_list[0]!r}"
    )
    # Sanity: older Grok 4 fast variants still listed as fallbacks.
    assert "grok-4-fast-reasoning" in xai_list
    assert "grok-4-fast-non-reasoning" in xai_list


# ── Escalation chain order ────────────────────────────────────────────────

def test_xai_first_in_escalation_chain():
    from src.runtime.model_selector import _REMOTE_ESCALATION_CHAIN
    assert _REMOTE_ESCALATION_CHAIN, "escalation chain is empty"
    sentinel, env_key, label = _REMOTE_ESCALATION_CHAIN[0]
    assert sentinel == "__xai__"
    assert env_key == "XAI_API_KEY"
    assert label == "xAI"


def test_chain_still_contains_other_providers():
    """xAI was promoted, not exclusive — other providers must remain."""
    from src.runtime.model_selector import _REMOTE_ESCALATION_CHAIN
    sentinels = {entry[0] for entry in _REMOTE_ESCALATION_CHAIN}
    for required in (
        "__cerebras__", "__github__", "__sambanova__",
        "__deepseek__", "__cohere__", "__openrouter__", "__groq__",
    ):
        assert required in sentinels, f"chain dropped {required}"


# ── Sentinel specs ─────────────────────────────────────────────────────────

def test_xai_sentinel_uses_grok43():
    from src.runtime.model_selector import _REMOTE_SENTINEL_SPECS
    spec = _REMOTE_SENTINEL_SPECS.get("__xai__")
    assert spec is not None
    model, base_url, env_key = spec
    assert model == "grok-4.3", (
        f"__xai__ sentinel default model should be grok-4.3, got {model!r}")
    assert base_url == "https://api.x.ai/v1"
    assert env_key == "XAI_API_KEY"


# ── llm_provider _REMOTE_PROVIDERS ─────────────────────────────────────────

def test_remote_providers_xai_uses_grok43():
    from src.runtime.llm_provider import _REMOTE_PROVIDERS
    xai = next(
        (p for p in _REMOTE_PROVIDERS if p[0] == "xai"), None)
    assert xai is not None, "_REMOTE_PROVIDERS missing xai entry"
    # Tuple shape: (name, env_key, base_url, config_key, default_model, extra_env)
    assert xai[4] == "grok-4.3", (
        f"_REMOTE_PROVIDERS xai default_model should be grok-4.3, "
        f"got {xai[4]!r}"
    )


# ── Context window registry ───────────────────────────────────────────────

class TestGrokContextWindows:
    @pytest.mark.parametrize("model,expected", [
        ("grok-4.3", 256000),
        ("grok-4-fast-reasoning", 256000),
        ("grok-4-fast-non-reasoning", 256000),
        ("grok-4", 256000),
        ("grok-3", 131072),
    ])
    def test_grok_4x_context_windows(self, model, expected):
        from src.runtime.model_selector import context_window_for
        assert context_window_for(model) == expected

    def test_generic_grok_fallback(self):
        """Older Grok models (grok-2, grok-1) hit the generic 128K
        pattern, since we don't have specific entries for them."""
        from src.runtime.model_selector import context_window_for
        # grok-2 should fall through to the generic "grok" pattern (128K)
        assert context_window_for("grok-2") == 128000
