# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Ollama/OpenRouter/HuggingFace + Swarm + LangChain layer
UPDATED v4.2: Fixed for model_priority.yaml (no Python module needed).
Now loads the YAML directly with yaml.safe_load and respects priority_groq etc.
Explicit Groq support + automatic base_url/api_key for Groq key.
This eliminates the ModuleNotFoundError and 401 Invalid API Key.
"""
from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path

# ── Robust config loading ──────────────────────
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml")
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

inference = config.get('inference', {})
engine = inference.get('engine', 'openrouter').lower()
base_url = inference.get('base_url')
model = inference.get('model')

# ── MODEL PRIORITY CONSOLIDATION FROM YAML (fixed) ─────────────────────────────
MODEL_PRIORITY_PATH = Path("config/model_priority.yaml")
if MODEL_PRIORITY_PATH.exists():
    print(f"✅ Using centralized model priority from {MODEL_PRIORITY_PATH}")
    with open(MODEL_PRIORITY_PATH, encoding="utf-8") as f:
        priority_data = yaml.safe_load(f)
    
    if engine == "groq" or engine == "openrouter":
        model = priority_data.get("priority_groq", [model])[0]
        print(f"   → Overrode model to priority_groq[0]: {model}")
    elif engine == "huggingface":
        model = priority_data.get("priority_huggingface", [model])[0]
        print(f"   → Overrode model to priority_huggingface[0]: {model}")
    elif engine == "anthropic":
        model = priority_data.get("priority_anthropic", [model])[0]
        print(f"   → Overrode model to priority_anthropic[0]: {model}")
    elif engine == "ollama" or "ollama" in str(base_url).lower():
        model = priority_data.get("priority_ollama", [model])[0]
        print(f"   → Overrode model to priority_ollama[0]: {model}")
    else:
        print("   → No override for current engine")
else:
    print("⚠️ model_priority.yaml not found — using config.yaml model")

# ── SECURITY: API keys from .env ───────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

# ── GROQ EXPLICIT SUPPORT ─────────────────────────────────────────────
if engine == "groq":
    base_url = "https://api.groq.com/openai/v1"
    print(f"🚀 GROQ ENGINE FORCED — using {model} with your Groq key")

# ── MODEL SANITY CHECK ───────────────────────────────────────────
print("\n" + "="*80)
print(f"🚀 LLM STARTUP SANITY CHECK")
print(f"   Engine : {engine.upper()}")
print(f"   Model  : {model}")
print(f"   API Key length : {len(api_key)} chars (Groq/OpenRouter)")
print("="*80 + "\n")

if base_url and engine in ('groq', 'openrouter', 'ollama'):
    os.environ['OPENAI_BASE_URL'] = base_url
    os.environ['OPENAI_API_KEY'] = api_key

if engine in ('groq', 'openrouter', 'ollama') and base_url:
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

def _try_anthropic(m, temperature):
    """Try Anthropic/Claude backend."""
    from langchain_anthropic import ChatAnthropic
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatAnthropic ({m})")
    return ChatAnthropic(model=m, api_key=key, temperature=temperature, max_tokens=4096)

def _try_groq(m, temperature):
    """Try Groq backend (OpenAI-compatible)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Groq ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.groq.com/openai/v1", openai_api_key=key, temperature=temperature)

def _try_openrouter(m, temperature):
    """Try OpenRouter backend (OpenAI-compatible)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/OpenRouter ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://openrouter.ai/api/v1", openai_api_key=key, temperature=temperature)

def _try_huggingface(m, temperature):
    """Try HuggingFace backend."""
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip() or os.getenv("HF_TOKEN", "").strip()
    if not token:
        return None
    try:
        from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
    except ImportError:
        print("❌ pip install langchain-huggingface")
        return None
    task = "conversational" if "llama" in str(m).lower() else "text-generation"
    endpoint = HuggingFaceEndpoint(repo_id=m, task=task, huggingfacehub_api_token=token, temperature=temperature, max_new_tokens=2048, streaming=False)
    llm = ChatHuggingFace(llm=endpoint) if "llama" in str(m).lower() else endpoint
    print(f"✅ REAL LLM: HuggingFace ({m})")
    return llm

def _try_ollama(m, temperature, url=None):
    """Try local Ollama backend. Cycles through fallback_local models if the requested model isn't available."""
    from langchain_ollama import ChatOllama
    url = url or os.getenv("OLLAMA_HOST", "http://localhost:11434")

    # Build model list: requested model first, then fallback_local from config
    models_to_try = [m]
    try:
        _mp = Path("config/model_priority.yaml")
        if _mp.exists():
            with open(_mp) as _f:
                _pd = yaml.safe_load(_f)
            for fallback in _pd.get("fallback_local", []):
                if fallback not in models_to_try:
                    models_to_try.append(fallback)
    except Exception:
        pass

    for candidate_model in models_to_try:
        try:
            llm = ChatOllama(model=candidate_model, base_url=url, temperature=temperature)
            llm.invoke("hi")  # verify model is actually available
            print(f"✅ REAL LLM: ChatOllama ({candidate_model})")
            return llm
        except Exception:
            print(f"   ↳ Ollama model '{candidate_model}' not available")
            continue

    print("⚠️ No local Ollama models available")
    return None

# ── Fallback chain: maps engine name → (try_fn, default_model) ──
_FALLBACK_CHAIN = [
    ("anthropic", _try_anthropic, "claude-sonnet-4-20250514"),
    ("groq",      _try_groq,      "llama-3.3-70b-versatile"),
    ("openrouter", _try_openrouter, "nvidia/nemotron-nano-9b-v2:free"),
    ("huggingface", _try_huggingface, "meta-llama/Llama-3.3-70B-Instruct"),
    ("ollama",    _try_ollama,     "llama3.2:latest"),
]

def get_llm(temperature: float = 0.0):
    """Get the best available LLM. Tries the configured engine first, then falls back through all providers."""

    # 1. Try the configured engine with the configured model
    for name, try_fn, _default_model in _FALLBACK_CHAIN:
        if engine == name or (name == "ollama" and ("ollama" in str(base_url).lower() or "11434" in str(base_url))):
            try:
                llm = try_fn(model, temperature)
                if llm:
                    return llm
                print(f"⚠️ {name.upper()} configured but no API key found — trying fallbacks...")
            except Exception as e:
                print(f"❌ {name.upper()} failed: {e} — trying fallbacks...")
            break

    # 2. Auto-fallback: try every provider in priority order
    for name, try_fn, default_model in _FALLBACK_CHAIN:
        if name == engine:
            continue  # already tried above
        try:
            llm = try_fn(default_model, temperature)
            if llm:
                print(f"   ↳ Auto-selected {name.upper()} as fallback")
                return llm
        except Exception as e:
            print(f"   ↳ {name.upper()} unavailable: {e}")

    print("⚠️ No LLM provider available — all fallbacks exhausted")
    return None

# Global
adapter = FociBackendAdapter()