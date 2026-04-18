# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Multi-provider LLM + Swarm + LangChain layer
UPDATED v5.0: Added Mistral, NVIDIA NIM, DeepInfra, Cloudflare Workers AI providers.
Full fallback chain: Groq → Anthropic → Cerebras → Mistral → Google → NVIDIA → OpenRouter → DeepInfra → HF → Cloudflare → Ollama
All new providers use OpenAI-compatible endpoints via ChatOpenAI.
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
    elif engine == "cerebras":
        model = priority_data.get("priority_cerebras", [model])[0]
        print(f"   → Overrode model to priority_cerebras[0]: {model}")
    elif engine == "mistral":
        model = priority_data.get("priority_mistral", [model])[0]
        print(f"   → Overrode model to priority_mistral[0]: {model}")
    elif engine == "google":
        model = priority_data.get("priority_google", [model])[0]
        print(f"   → Overrode model to priority_google[0]: {model}")
    elif engine == "nvidia":
        model = priority_data.get("priority_nvidia", [model])[0]
        print(f"   → Overrode model to priority_nvidia[0]: {model}")
    elif engine == "deepinfra":
        model = priority_data.get("priority_deepinfra", [model])[0]
        print(f"   → Overrode model to priority_deepinfra[0]: {model}")
    elif engine == "cloudflare":
        model = priority_data.get("priority_cloudflare", [model])[0]
        print(f"   → Overrode model to priority_cloudflare[0]: {model}")
    elif engine == "sambanova":
        model = priority_data.get("priority_sambanova", [model])[0]
        print(f"   → Overrode model to priority_sambanova[0]: {model}")
    elif engine == "github":
        model = priority_data.get("priority_github", [model])[0]
        print(f"   → Overrode model to priority_github[0]: {model}")
    elif engine == "deepseek":
        model = priority_data.get("priority_deepseek", [model])[0]
        print(f"   → Overrode model to priority_deepseek[0]: {model}")
    elif engine == "cohere":
        model = priority_data.get("priority_cohere", [model])[0]
        print(f"   → Overrode model to priority_cohere[0]: {model}")
    elif engine == "xai":
        model = priority_data.get("priority_xai", [model])[0]
        print(f"   → Overrode model to priority_xai[0]: {model}")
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

# ── ENGINE-SPECIFIC BASE URL OVERRIDES ─────────────────────────────────────
if engine == "groq":
    base_url = "https://api.groq.com/openai/v1"
    api_key = os.getenv("GROQ_API_KEY") or api_key
    print(f"🚀 GROQ ENGINE — using {model}")
elif engine == "cerebras":
    base_url = "https://api.cerebras.ai/v1"
    api_key = os.getenv("CEREBRAS_API_KEY") or api_key
    print(f"🚀 CEREBRAS ENGINE — using {model}")
elif engine == "mistral":
    base_url = "https://api.mistral.ai/v1"
    api_key = os.getenv("MISTRAL_API_KEY") or api_key
    print(f"🚀 MISTRAL ENGINE — using {model}")
elif engine == "google":
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    api_key = os.getenv("GOOGLE_API_KEY") or api_key
    print(f"🚀 GOOGLE GEMINI ENGINE — using {model}")
elif engine == "nvidia":
    base_url = "https://integrate.api.nvidia.com/v1"
    api_key = os.getenv("NVIDIA_API_KEY") or api_key
    print(f"🚀 NVIDIA NIM ENGINE — using {model}")
elif engine == "deepinfra":
    base_url = "https://api.deepinfra.com/v1/openai"
    api_key = os.getenv("DEEPINFRA_API_KEY") or api_key
    print(f"🚀 DEEPINFRA ENGINE — using {model}")
elif engine == "cloudflare":
    cf_account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    base_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/v1"
    api_key = os.getenv("CLOUDFLARE_API_KEY") or api_key
    print(f"🚀 CLOUDFLARE ENGINE — using {model}")
elif engine == "sambanova":
    base_url = "https://api.sambanova.ai/v1"
    api_key = os.getenv("SAMBANOVA_API_KEY") or api_key
    print(f"🚀 SAMBANOVA ENGINE — using {model}")
elif engine == "github":
    base_url = "https://models.github.ai/inference"
    api_key = os.getenv("GITHUB_MODELS_TOKEN") or api_key
    print(f"🚀 GITHUB MODELS ENGINE — using {model}")
elif engine == "deepseek":
    base_url = "https://api.deepseek.com/v1"
    api_key = os.getenv("DEEPSEEK_API_KEY") or api_key
    print(f"🚀 DEEPSEEK ENGINE — using {model}")
elif engine == "cohere":
    base_url = "https://api.cohere.ai/compatibility/v1"
    api_key = os.getenv("COHERE_API_KEY") or api_key
    print(f"🚀 COHERE ENGINE — using {model}")
elif engine == "xai":
    base_url = "https://api.x.ai/v1"
    api_key = os.getenv("XAI_API_KEY") or api_key
    print(f"🚀 XAI GROK ENGINE — using {model}")

# ── MODEL SANITY CHECK ───────────────────────────────────────────
print("\n" + "="*80)
print(f"🚀 LLM STARTUP SANITY CHECK")
print(f"   Engine : {engine.upper()}")
print(f"   Model  : {model}")
print(f"   API Key length : {len(api_key)} chars (Groq/OpenRouter)")
print("="*80 + "\n")

_openai_compat_engines = ('groq', 'openrouter', 'ollama', 'cerebras', 'mistral', 'google', 'nvidia', 'deepinfra', 'cloudflare', 'sambanova', 'github', 'deepseek', 'cohere', 'xai')
if base_url and engine in _openai_compat_engines:
    os.environ['OPENAI_BASE_URL'] = base_url
    os.environ['OPENAI_API_KEY'] = api_key

if engine in _openai_compat_engines and base_url:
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

def _try_cerebras(m, temperature):
    """Try Cerebras backend (OpenAI-compatible, 2600+ tok/s)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("CEREBRAS_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Cerebras ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.cerebras.ai/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_mistral(m, temperature):
    """Try Mistral backend (OpenAI-compatible, 1B tokens/month free)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Mistral ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.mistral.ai/v1", openai_api_key=key, temperature=temperature, max_tokens=4096, model_kwargs={"max_completion_tokens": None})

def _try_google(m, temperature):
    """Try Google Gemini backend (OpenAI-compatible)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Google Gemini ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_nvidia(m, temperature):
    """Try NVIDIA NIM backend (OpenAI-compatible, 1000 free credits)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/NVIDIA NIM ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://integrate.api.nvidia.com/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_deepinfra(m, temperature):
    """Try DeepInfra backend (OpenAI-compatible, free credits)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("DEEPINFRA_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/DeepInfra ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.deepinfra.com/v1/openai", openai_api_key=key, temperature=temperature, max_tokens=4096)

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

def _try_cloudflare(m, temperature):
    """Try Cloudflare Workers AI backend (OpenAI-compatible, 10K neurons/day free)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("CLOUDFLARE_API_KEY", "").strip()
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if not key or not account_id:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Cloudflare ({m})")
    return ChatOpenAI(model=m, openai_api_base=f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1", openai_api_key=key, temperature=temperature, max_tokens=2048)

def _try_sambanova(m, temperature):
    """Try SambaNova backend (OpenAI-compatible, fast 70B inference)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("SAMBANOVA_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/SambaNova ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.sambanova.ai/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_github(m, temperature):
    """Try GitHub Models backend (OpenAI-compatible, GPT-4o / o3 / Grok-3 access)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("GITHUB_MODELS_TOKEN", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/GitHub Models ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://models.github.ai/inference", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_deepseek(m, temperature):
    """Try DeepSeek direct backend (OpenAI-compatible, 5M free tokens)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/DeepSeek ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.deepseek.com/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_cohere(m, temperature):
    """Try Cohere backend via OpenAI-compat endpoint (Command R+, 1K req/month)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("COHERE_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/Cohere ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.cohere.ai/compatibility/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

def _try_xai(m, temperature):
    """Try xAI/Grok backend (OpenAI-compatible, $25 signup credits)."""
    from langchain_openai import ChatOpenAI
    key = os.getenv("XAI_API_KEY", "").strip()
    if not key:
        return None
    print(f"✅ REAL LLM: ChatOpenAI/xAI Grok ({m})")
    return ChatOpenAI(model=m, openai_api_base="https://api.x.ai/v1", openai_api_key=key, temperature=temperature, max_tokens=4096)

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
    ("groq",        _try_groq,        "llama-3.3-70b-versatile"),
    ("anthropic",   _try_anthropic,   "claude-sonnet-4-20250514"),
    ("cerebras",    _try_cerebras,    "llama3.1-8b"),
    ("mistral",     _try_mistral,     "mistral-small-latest"),
    ("google",      _try_google,      "gemini-2.5-flash"),
    ("nvidia",      _try_nvidia,      "nvidia/llama-3.3-70b-instruct"),
    ("sambanova",   _try_sambanova,   "Meta-Llama-3.3-70B-Instruct"),
    ("deepseek",    _try_deepseek,    "deepseek-chat"),
    ("xai",         _try_xai,         "grok-4-fast-non-reasoning"),
    ("github",      _try_github,      "openai/gpt-4o"),
    ("cohere",      _try_cohere,      "command-r-plus-08-2024"),
    ("openrouter",  _try_openrouter,  "nvidia/nemotron-nano-9b-v2:free"),
    ("deepinfra",   _try_deepinfra,   "meta-llama/Llama-3.3-70B-Instruct"),
    ("huggingface", _try_huggingface, "meta-llama/Llama-3.3-70B-Instruct"),
    ("cloudflare",  _try_cloudflare,  "@cf/meta/llama-3.2-3b-instruct"),
    ("ollama",      _try_ollama,      "llama3.2:latest"),
]

_USE_UNIFIED_PROVIDER = os.getenv("FOCI_UNIFIED_LLM", "1") == "1"


def get_llm(temperature: float = 0.0):
    """Get the best available LLM. Delegates to unified LLMProvider when enabled (default).
    Falls back to legacy per-provider chain when FOCI_UNIFIED_LLM=0."""

    if _USE_UNIFIED_PROVIDER:
        try:
            from src.runtime.llm_provider import LLMProvider
            provider = LLMProvider()
            return provider.get_llm(remote=True)
        except Exception as e:
            print(f"⚠️ Unified LLMProvider failed ({e}), falling back to legacy chain")

    # Legacy fallback chain (preserved for rollback via FOCI_UNIFIED_LLM=0)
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