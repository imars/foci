# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Ollama/OpenRouter/HuggingFace + Swarm + LangChain layer
Fully dynamic LLM provider support (zero code changes to switch engines)
FINAL BULLETPROOF NUCLEAR FIX v4 + MODEL PRIORITY CONSOLIDATION:
If config/model_priority.py exists, we load it preferentially and override model
from config/config.yaml. This centralises all model selection in one place.
"""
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
model = inference.get('model')  # may be overridden by model_priority.py

# ── MODEL PRIORITY CONSOLIDATION (new) ─────────────────────────────────────────────
MODEL_PRIORITY_PATH = Path("config/model_priority.py")
if MODEL_PRIORITY_PATH.exists():
    print(f"✅ Using centralized model priority from {MODEL_PRIORITY_PATH}")
    import sys
    sys.path.insert(0, str(MODEL_PRIORITY_PATH.parent))
    import model_priority
    if engine == "huggingface":
        model = model_priority.priority_huggingface[0]
        print(f"   → Overrode model to priority_huggingface[0]: {model}")
    elif engine == "ollama" or "ollama" in str(base_url).lower():
        model = model_priority.priority_ollama[0]
        print(f"   → Overrode model to priority_ollama[0]: {model}")
    else:
        print("   → No override for current engine")
else:
    print("ℹ️  config/model_priority.py not found — falling back to config/config.yaml model")

# ── SECURITY: API keys from .env (never commit keys) ───────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key = os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

# ── MODEL SANITY CHECK (loud banner) ───────────────────────────────────────────
print("\n" + "="*80)
print(f"🚀 LLM STARTUP SANITY CHECK")
print(f"   Engine : {engine.upper()}")
print(f"   Model  : {model}")
print(f"   HF Token length : {len(hf_token)} chars")
print("="*80 + "\n")

if not api_key.strip() and engine != 'huggingface':
    print("⚠️ WARNING: OPENROUTER_API_KEY not set in .env")
if not hf_token.strip() and engine == 'huggingface':
    print("⚠️ WARNING: HUGGINGFACEHUB_API_TOKEN not set in .env → WILL FALL BACK TO MOCK")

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
    """Fully dynamic LLM factory — any provider is chosen ONLY from config.yaml + .env"""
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

    # Hugging Face — ULTIMATE NUCLEAR FIX v4 + SANITY
    if engine == "huggingface":
        if not hf_token.strip():
            print("⚠️ MOCK LLM: No HUGGINGFACEHUB_API_TOKEN → returning None (safety fallback)")
            return None
        try:
            from langchain_huggingface import HuggingFaceEndpoint
        except ImportError:
            print("❌ pip install langchain-huggingface")
            return None

        model_lower = str(model).lower()
        if "llama" in model_lower:
            task = "conversational"
            print("\n" + "="*90)
            print("🔥🔥🔥🔥🔥 ULTIMATE HF LLAMA FIX v4 ACTIVATED 🔥🔥🔥🔥🔥")
            print(f"FORCE task='conversational' + ChatHuggingFace wrapper for model: {model}")
            print("This resolves planner error: 'not supported for task text-generation'")
            print(f"✅ REAL HF INFERENCE ACTIVE — {model} (free tier)")
            print("="*90 + "\n")
        else:
            task = "text-generation"
            print(f"[HF] Using standard task='text-generation' for non-Llama model: {model}")

        endpoint = HuggingFaceEndpoint(
            repo_id=model,
            task=task,
            huggingfacehub_api_token=hf_token,
            temperature=temperature,
            max_new_tokens=2048,
            streaming=False,
            stop_sequences=["\n\n", "Human:", "Assistant:"],
        )

        if "llama" in model_lower:
            try:
                from langchain_huggingface import ChatHuggingFace
                llm = ChatHuggingFace(llm=endpoint)
                print("[HF] Wrapped with ChatHuggingFace for full chat compatibility (planner 100% real)")
            except ImportError:
                print("⚠️ pip install langchain-huggingface[chat] if needed — falling back to endpoint")
                llm = endpoint
        else:
            llm = endpoint

        print(f"[HF DEBUG] Created {type(llm).__name__} with task='{task}' for {model}")
        print("✅ REAL LLM: ChatHuggingFace (live HF Inference)")
        return llm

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