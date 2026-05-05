# src/runtime/model_selector.py
"""ModelSelector — dynamic model discovery, task-based selection, and escalation."""
import os
import json
import urllib.request
from pathlib import Path
from typing import Optional
import yaml
from langchain_ollama import ChatOllama

_CONFIG_PATH = Path("config/model_selector.yaml")
try:
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f)
except Exception:
    _CONFIG = {}


# Phase 5 — context-window registry. Static mapping of model name
# patterns → context window in tokens. First match wins. Loaded once at
# module import; live updates require a restart.
_CTX_WINDOW_CONFIG_PATH = Path("config/model_context_windows.yaml")
try:
    with open(_CTX_WINDOW_CONFIG_PATH, encoding="utf-8") as f:
        _CTX_CONFIG = yaml.safe_load(f) or {}
except Exception:
    _CTX_CONFIG = {}

_DEFAULT_CONTEXT_WINDOW = int(_CTX_CONFIG.get("default", 8192))
_CONTEXT_PATTERNS: list[tuple[str, int]] = [
    (str(p.get("match", "")), int(p.get("context", _DEFAULT_CONTEXT_WINDOW)))
    for p in (_CTX_CONFIG.get("patterns") or [])
    if p.get("match")
]


def context_window_for(model_name: str) -> int:
    """Return the context window (tokens) for a model name.

    Pattern-matches against config/model_context_windows.yaml; falls
    back to the configured default (8192) for unknown models.
    First match wins — patterns ordered most-specific first in the YAML.
    """
    if not model_name:
        return _DEFAULT_CONTEXT_WINDOW
    name = str(model_name)
    for pattern, ctx in _CONTEXT_PATTERNS:
        if pattern and pattern in name:
            return ctx
    return _DEFAULT_CONTEXT_WINDOW


# Remote providers reachable via an __<name>__ sentinel, ordered by escalation
# preference. All of these are wired into the pre-warmed pool in llm_provider.py
# (PRs #305/#309). The coder's retry loop walks this chain before (or after,
# depending on current model size) walking up through local Ollama models.
_REMOTE_ESCALATION_CHAIN = [
    # xAI promoted to first preference (2026-05-05): Grok 4.3 with paid
    # API key gives strong reasoning at competitive cost-per-token, so
    # we try it before falling back to free-tier providers.
    ("__xai__",         "XAI_API_KEY",          "xAI"),
    ("__cerebras__",    "CEREBRAS_API_KEY",     "Cerebras"),
    ("__github__",      "GITHUB_MODELS_TOKEN",  "GitHub Models"),
    ("__sambanova__",   "SAMBANOVA_API_KEY",    "SambaNova"),
    ("__deepseek__",    "DEEPSEEK_API_KEY",     "DeepSeek"),
    ("__cohere__",      "COHERE_API_KEY",       "Cohere"),
    ("__openrouter__",  "OPENROUTER_API_KEY",   "OpenRouter"),
    ("__groq__",        "GROQ_API_KEY",         "Groq"),
]

# Per-sentinel model/base-url/env-var spec. Used by get_llm() to construct a
# ChatOpenAI-compatible client on demand. Matches priority_<provider>[0] /
# base_url in config/model_priority.yaml. __groq__ is special-cased below.
_REMOTE_SENTINEL_SPECS = {
    "__cerebras__":    ("llama3.1-8b",                   "https://api.cerebras.ai/v1",              "CEREBRAS_API_KEY"),
    "__github__":      ("openai/gpt-4.1",                "https://models.github.ai/inference",      "GITHUB_MODELS_TOKEN"),
    "__sambanova__":   ("Meta-Llama-3.3-70B-Instruct",   "https://api.sambanova.ai/v1",             "SAMBANOVA_API_KEY"),
    "__deepseek__":    ("deepseek-chat",                 "https://api.deepseek.com/v1",             "DEEPSEEK_API_KEY"),
    "__xai__":         ("grok-4.3",                      "https://api.x.ai/v1",                     "XAI_API_KEY"),
    "__cohere__":      ("command-r-plus-08-2024",        "https://api.cohere.ai/compatibility/v1",  "COHERE_API_KEY"),
    "__openrouter__":  ("qwen/qwen3-coder:free",         "https://openrouter.ai/api/v1",            "OPENROUTER_API_KEY"),
}

# Below this parameter size (in billions) the escalation prefers a healthy
# remote provider over the next-larger local model. This is what routes
# small-local failures (qwen3:1.7b → llama3.2:latest → qwen3:4b) into the
# GitHub Models tier instead of churning through more undersized locals.
_REMOTE_PREFERRED_BELOW_PARAMS = 8.0


def _is_remote_sentinel(model_name: str) -> bool:
    """Any __<name>__ string refers to a remote provider, not an Ollama model."""
    return bool(model_name) and model_name.startswith("__") and model_name.endswith("__")


def _parse_param_size(size_str: str) -> float:
    """Parse '8.2B' or '494.03M' into billions."""
    s = size_str.strip().upper()
    if s.endswith("B"):
        return float(s[:-1])
    if s.endswith("M"):
        return float(s[:-1]) / 1000.0
    try:
        return float(s)
    except ValueError:
        return 0.0


class ModelSelector:
    """Discovers available models, selects the best one for a task,
    and escalates to larger models when the coder is stuck."""

    def __init__(self):
        self.ollama_host = _CONFIG.get("ollama_host", os.getenv("OLLAMA_HOST", "http://localhost:11434"))
        self.embedding_families = set(_CONFIG.get("embedding_families", ["bert", "nomic-bert"]))
        self.slow_reasoning_prefixes = _CONFIG.get("slow_reasoning_models", ["deepseek-r1"])
        self.complexity_keywords = _CONFIG.get("complexity", {})
        self.tier_config = _CONFIG.get("tiers", {})
        self.escalation_threshold = _CONFIG.get("escalation_threshold", 2)
        self._models_cache: list[dict] | None = None
        # Models/sentinels marked unavailable for this session (e.g. 429
        # weekly-quota). Checked by escalate() and _usable_models() so
        # the rest of the session stops picking dead targets.
        self._disabled_models: set[str] = set()
        print(f"✅ [ModelSelector] Initialized (ollama: {self.ollama_host})")

    def mark_unavailable(self, model_name: str) -> None:
        """Exclude a model/sentinel from future selection and escalation
        for the lifetime of this ModelSelector (session)."""
        if not model_name:
            return
        if model_name not in self._disabled_models:
            self._disabled_models.add(model_name)
            print(f"🚫 [ModelSelector] {model_name} marked unavailable for this session")

    def is_model_available(self, model_name: str) -> bool:
        return model_name not in self._disabled_models

    def discover_models(self) -> list[dict]:
        """Query Ollama API for installed models, sorted by parameter size ascending."""
        if self._models_cache is not None:
            return self._models_cache
        models = []
        try:
            req = urllib.request.urlopen(f"{self.ollama_host}/api/tags", timeout=5)
            data = json.loads(req.read())
            for m in data.get("models", []):
                family = m["details"].get("family", "")
                if family in self.embedding_families:
                    continue
                param_str = m["details"].get("parameter_size", "0")
                params_b = _parse_param_size(param_str)
                is_slow = any(m["name"].startswith(prefix) for prefix in self.slow_reasoning_prefixes)
                models.append({
                    "name": m["name"],
                    "params_b": params_b,
                    "family": family,
                    "quantization": m["details"].get("quantization_level", ""),
                    "slow_reasoning": is_slow,
                })
            models.sort(key=lambda x: x["params_b"])
        except Exception as e:
            print(f"⚠️ [ModelSelector] Ollama discovery failed: {e}")
        self._models_cache = models
        print(f"✅ [ModelSelector] Discovered {len(models)} models: {[m['name'] for m in models]}")
        return models

    def classify_complexity(self, query: str) -> str:
        """Classify task complexity based on keywords.
        Simple is checked first so 'hello world web app' doesn't match
        'web app' as moderate before 'hello world' as simple."""
        lower = query.lower()
        # Simple keywords take priority — prevents over-classifying trivial tasks
        simple_kw = self.complexity_keywords.get("simple", [])
        if any(kw in lower for kw in simple_kw):
            return "simple"
        for level in ("complex", "moderate"):
            keywords = self.complexity_keywords.get(level, [])
            if any(kw in lower for kw in keywords):
                return level
        return "moderate"  # default

    def _tier_for_complexity(self, complexity: str) -> str:
        """Map complexity to minimum tier."""
        return {"simple": "simple", "moderate": "moderate", "complex": "complex"}.get(complexity, "moderate")

    def _min_params_for_tier(self, tier: str) -> float:
        """Get minimum parameter size for a tier."""
        cfg = self.tier_config.get(tier, {})
        return cfg.get("min_params_b", 0.0)

    def _usable_models(self) -> list[dict]:
        """Return models suitable for code generation (excludes slow reasoning
        models and any this session has marked unavailable)."""
        return [
            m for m in self.discover_models()
            if not m.get("slow_reasoning", False)
            and m["name"] not in self._disabled_models
        ]

    def get_model_params(self, model_name: str) -> float:
        """Return parameter count in billions for a model.

        Prefer the real size from Ollama's /api/tags (e.g. 671B for
        deepseek-v3.1:671b-cloud) so escalate() doesn't see the same
        cloud model as simultaneously "smaller" (100.0) and "larger"
        (671.0) than itself. Remote sentinels and unknown cloud models
        fall back to 100.0 as a sensible "large" default.
        """
        if _is_remote_sentinel(model_name):
            return 100.0
        for m in self.discover_models():
            if m["name"] == model_name:
                return m["params_b"]
        if "cloud" in model_name:
            return 100.0
        return 0.0

    def context_window(self, model_name: str) -> int:
        """Instance method shim around the module-level helper."""
        return context_window_for(model_name)

    def models_meeting_context(self, min_tokens: int) -> list[dict]:
        """Filter discovered models to those whose context window is at
        least `min_tokens`. Used by Phase 5 context-aware selection."""
        return [
            m for m in self._usable_models()
            if context_window_for(m["name"]) >= min_tokens
        ]

    def select_model(self, query: str, preference: str = None,
                     iterative_refinement: bool = False,
                     min_context: Optional[int] = None) -> str:
        """Select the best available model for a task.
        Args:
            query: The task description (used for complexity classification).
            preference: User preference — "local" forces local-only models,
                       "cloud" prefers cloud, or a specific model name.
            iterative_refinement: When True, the coder is running a
                       conversational fix turn where surgical SEARCH/REPLACE
                       edits are strongly preferred. Tool mode requires a
                       model large enough to emit valid structured JSON
                       (~3B params — see coder._should_use_tool_mode
                       min_model_params_b floor), so "simple"-classified
                       prompts get bumped to the "moderate" tier to unblock
                       surgical edits. Fresh builds ignore this flag.
            min_context: Phase 5 — if set, filter out models whose
                       context window (per config/model_context_windows.yaml)
                       is smaller than this. Allows large-context turns
                       (long file reads, deep audits) to escalate beyond
                       the small local L1 default.
        """
        models = self._usable_models()
        if min_context is not None and min_context > 0:
            filtered = [
                m for m in models
                if context_window_for(m["name"]) >= int(min_context)
            ]
            if filtered:
                models = filtered
            else:
                print(
                    f"⚠️ [ModelSelector] No model meets min_context={min_context}; "
                    "falling back to all usable models"
                )
        if not models:
            return "qwen3:4b"  # hardcoded fallback

        # Handle special remote API sentinels
        if preference == "__openrouter__":
            print(f"🎯 [ModelSelector] Routed to OpenRouter (model_hint)")
            return "__openrouter__"
        if preference == "__groq__":
            print(f"🎯 [ModelSelector] Routed to Groq (model_hint)")
            return "__groq__"
        if preference == "__cerebras__":
            print(f"🎯 [ModelSelector] Routed to Cerebras (model_hint)")
            return "__cerebras__"

        # Handle specific model name preference
        if preference and preference not in ("local", "cloud"):
            for m in models:
                if preference in m["name"]:
                    print(f"🎯 [ModelSelector] User requested '{preference}' → {m['name']}")
                    return m["name"]
            print(f"⚠️ [ModelSelector] Requested model '{preference}' not found, falling back to auto")

        # Handle "cloud" preference
        if preference == "cloud":
            # Prefer cloud-hosted models
            for m in models:
                if "cloud" in m["name"]:
                    print(f"🎯 [ModelSelector] User requested cloud → {m['name']}")
                    return m["name"]
            # Fall through to remote APIs
            openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
            if openrouter_key:
                print(f"🎯 [ModelSelector] User requested cloud → OpenRouter")
                return "__openrouter__"

        complexity = self.classify_complexity(query)
        tier = self._tier_for_complexity(complexity)
        # Iterative refinement needs surgical tool-mode edits, which gate on
        # ~3B params. Bump "simple" up to "moderate" so a tool-mode-capable
        # model wins even for short fix prompts like "typo on line 42".
        if iterative_refinement and tier == "simple":
            print(f"🔧 [ModelSelector] Iterative refinement — bumping simple → moderate for tool-mode capability")
            tier = "moderate"
        min_params = self._min_params_for_tier(tier)

        # Handle "local" preference — skip remote APIs, but still
        # respect complexity tiers so simple tasks use small fast models.
        if preference == "local":
            local_models = [m for m in models if "cloud" not in m["name"]]
            if local_models:
                # Find smallest local model that meets the tier requirement
                for m in local_models:
                    if m["params_b"] >= min_params:
                        print(f"🎯 [ModelSelector] LOCAL + {complexity} → {m['name']} ({m['params_b']}B)")
                        return m["name"]
                # No model meets tier — use largest available local model
                best = local_models[-1]
                print(f"🎯 [ModelSelector] LOCAL fallback → {best['name']} ({best['params_b']}B)")
                return best["name"]
            print(f"⚠️ [ModelSelector] No local models available, using best available")

        # Find smallest usable model that meets the tier requirement
        for m in models:
            if m["params_b"] >= min_params:
                print(f"🎯 [ModelSelector] Task '{query[:40]}...' → complexity={complexity}, selected={m['name']} ({m['params_b']}B)")
                return m["name"]

        # No usable model large enough — check remote APIs for complex tasks
        # (skip if user requested "local")
        if complexity == "complex" and preference != "local":
            openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
            if openrouter_key:
                print(f"🎯 [ModelSelector] Complex task, no local model big enough → OpenRouter")
                return "__openrouter__"

        # Fall back to the largest usable local model
        best = models[-1] if models else None
        if best:
            print(f"🎯 [ModelSelector] No model meets tier={tier} ({min_params}B+), using largest usable: {best['name']}")
            return best["name"]
        return "qwen3:4b"

    def escalate(self, current_model: str) -> Optional[str]:
        """Find the next larger model after current_model. Returns None if at the top.
        Skips models marked unavailable via mark_unavailable() (e.g. after a 429),
        and never returns current_model itself.
        Uses get_model_params() to handle cloud/remote sentinels (__openrouter__, __groq__, *cloud*)."""
        models = self._usable_models()
        current_params = self.get_model_params(current_model)
        is_local = bool(current_model) and not _is_remote_sentinel(current_model)

        # If the current model is an undersized local, walking up to the
        # next local (still < 8B) wastes a retry on a model that is just
        # as unlikely to succeed. Jump to the remote tier first so the
        # coder can reach GitHub Models / PR #305 providers. Only do this
        # when a healthy, credentialed remote is actually available —
        # otherwise we fall through to the local ladder below.
        if is_local and current_params < _REMOTE_PREFERRED_BELOW_PARAMS:
            remote = self._pick_remote_sentinel(current_model)
            if remote:
                return remote

        # Find the next usable model that's strictly larger, skipping the
        # current model itself (guards against get_model_params / discover
        # size mismatches) and anything marked unavailable this session.
        for m in models:
            if m["name"] == current_model:
                continue
            if m["name"] in self._disabled_models:
                continue
            if m["params_b"] > current_params:
                print(f"⬆️ [ModelSelector] Escalating: {current_model} → {m['name']} ({m['params_b']}B)")
                return m["name"]

        # All local models exhausted — try cloud/remote providers.
        remote = self._pick_remote_sentinel(current_model)
        if remote:
            return remote

        print(f"⚠️ [ModelSelector] No larger model available — {current_model} is the best we have")
        return None

    def _pick_remote_sentinel(self, current_model: str) -> Optional[str]:
        """Return the first remote sentinel in _REMOTE_ESCALATION_CHAIN that
        is credentialed (env var set), not the caller's current model, and
        not marked unavailable this session. Returns None if nothing in the
        chain is usable."""
        for sentinel, env_key, label in _REMOTE_ESCALATION_CHAIN:
            if sentinel == current_model:
                continue
            if sentinel in self._disabled_models:
                continue
            if not os.getenv(env_key, "").strip():
                continue
            print(f"⬆️ [ModelSelector] Escalating to {label} ({sentinel})")
            return sentinel
        return None

    def select_remote_provider(self, query: str, preference: str = None) -> Optional[str]:
        """Select a remote provider appropriate for the task complexity.
        Returns a provider name (e.g. 'groq', 'cerebras') that maps to the
        pre-warmed pool in llm_provider.py, or None to use the default LLM.

        Filters candidates by health status via ProviderHealthRegistry.
        """
        if preference == "local":
            return None  # local preference = only use local models
        if preference and preference not in ("local", "cloud"):
            return None  # specific model requested, don't override

        complexity = self.classify_complexity(query)
        remote_tiers = _CONFIG.get("remote_tiers", {})
        tier_cfg = remote_tiers.get(complexity, remote_tiers.get("moderate", {}))
        candidates = tier_cfg.get("providers", [])

        if not candidates:
            return None

        # Filter by health
        try:
            from src.runtime.provider_health import ProviderHealthRegistry
            health = ProviderHealthRegistry.get_instance()
            for provider in candidates:
                if health.is_available(provider):
                    print(f"🎯 [ModelSelector] Remote tier: {complexity} → {provider}")
                    return provider
            print(f"⚠️ [ModelSelector] All {complexity}-tier providers unavailable, using default")
        except Exception:
            # Health registry not available, return first candidate
            if candidates:
                return candidates[0]
        return None

    def get_llm(self, model_name: str, temperature: float = 0.3):
        """Create an LLM instance for the given model name."""
        if model_name == "__groq__":
            from langchain_groq import ChatGroq
            return ChatGroq(model="llama-3.3-70b-versatile", temperature=temperature, max_tokens=4096)
        if model_name in _REMOTE_SENTINEL_SPECS:
            from langchain_openai import ChatOpenAI
            model, base_url, env_key = _REMOTE_SENTINEL_SPECS[model_name]
            return ChatOpenAI(
                model=model,
                openai_api_base=base_url,
                openai_api_key=os.getenv(env_key),
                temperature=temperature,
                max_tokens=4096,
            )

        # Cloud-hosted models need longer timeout and generous token limit
        is_cloud = "cloud" in model_name
        return ChatOllama(
            model=model_name,
            base_url=self.ollama_host,
            temperature=temperature,
            timeout=600 if is_cloud else 120,
            num_predict=16384 if is_cloud else 4096,
        )


# Singleton
_instance: ModelSelector | None = None
def get_model_selector() -> ModelSelector:
    global _instance
    if _instance is None:
        _instance = ModelSelector()
    return _instance
