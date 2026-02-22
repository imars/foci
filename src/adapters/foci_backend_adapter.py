# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Ollama/OpenRouter/HuggingFace + Swarm + LangChain layer
Fully dynamic LLM provider support (zero code changes to switch engines)
FINAL BULLETPROOF NUCLEAR FIX v5 + GROQ INTEGRATION:
- Now respects config/model_priority.yaml (no more .py warning)
- Removed duplicate LLM STARTUP SANITY CHECK banner (LLMProvider handles Groq cleanly)
- get_llm() respects real LLM from LLMProvider override first (prevents old HF/Mistral creation)
- All original engines preserved for future use"""

from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path

# ── Robust config loading (respects your new config/ directory) ──────────────────────
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml")  # legacy fallback

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

inference = config.get('inference', {})
engine = inference.get('engine', 'openrouter').lower()
base_url = inference.get('base_url')
model = inference.get('model')  # may be overridden by model_priority.yaml

# ── MODEL PRIORITY CONSOLIDATION (updated to .yaml – matches project standard) ───────
MODEL_PRIORITY_PATH = Path("config/model_priority.yaml")
if MODEL_PRIORITY_PATH.exists():
    print(f"✅ Using centralized model priority from {MODEL_PRIORITY_PATH}")
    with open(MODEL_PRIORITY_PATH) as f:
        priority_config = yaml.safe_load(f)
    if engine == "huggingface" and priority_config.get("priority_huggingface"):
        model = priority_config["priority_huggingface"][0]
        print(f" → Overrode model to priority_huggingface[0]: {model}")
    elif (engine == "ollama" or "ollama" in str(base_url).lower()) and priority_config.get("priority_ollama"):
        model = priority_config["priority_ollama"][0]
        print(f" → Overrode model to priority_ollama[0]: {model}")
    else:
        print(" → No override for current engine")
else:
    print("ℹ️ config/model_priority.yaml not found — falling back to config/config.yaml model")

# ── SECURITY: API keys from .env (never commit keys) ───────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key = os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

# ── NO MORE DUPLICATE BANNER (LLMProvider now owns clean Groq startup) ───────────

# Env for Swarm / OpenAI-compatible engines only
if base_url and engine in ('openrouter', 'ollama'):
    os.environ['OPENAI_BASE_URL'] = base_url
    os.environ['OPENAI_API_KEY'] = api_key

if engine in ('openrouter', 'ollama') and base_url:
    ollama_client = OpenAI(base_url=base_url, api_key=api_key)
else:
    ollama_client = None

class FociBackendAdapter:
    def __init__(self):
        self.swarm = Swarm(client=ollama_client) if ollama_client else None
        self.model = model

    def run_agent(self, agent, messages, context_vars=None):
        if not self.swarm:
            raise RuntimeError("Swarm only supported for OpenAI-compatible engines")
        return self.swarm.run(
            agent=agent,
            messages=messages,
            context_variables=context_vars or {},
            model_override=self.model
        )

def get_llm(temperature: float = 0.0):
    """Fully dynamic LLM factory — delegates to LLMProvider's real Groq/HF first"""
    # CRITICAL: if LLMProvider overrode us (Groq active), return the real LLM immediately
    global adapter_get_llm  # will be the lambda from LLMProvider after override
    if adapter_get_llm is not None and callable(adapter_get_llm):
        # This is the override path – we are inside LLMProvider control
        try:
            return adapter_get_llm()  # returns real Groq or HF
        except Exception:
            pass  # fallback below

    # Legacy fallback engines (kept for completeness)
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    # Ollama
    if engine == "ollama" or "ollama" in str(base_url).lower() or "11434" in str(base_url):
        print("✅ REAL LLM: ChatOllama")
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # OpenRouter / OpenAI-compatible
    if base_url:
        print("✅ REAL LLM: ChatOpenAI (OpenRouter/OpenAI compatible)")
        return ChatOpenAI(
            model=model,
            openai_api_base=base_url,
            openai_api_key=api_key,
            temperature=temperature,
        )

    print("⚠️ MOCK LLM: Unsupported engine → returning None")
    raise ValueError(f"Unsupported engine: {engine}")

# Global
adapter = FociBackendAdapter()