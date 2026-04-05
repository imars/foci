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

api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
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

def get_llm(temperature: float = 0.0):
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    if engine == "groq" or engine == "openrouter":
        print("✅ REAL LLM: ChatOpenAI (Groq/OpenRouter compatible)")
        return ChatOpenAI(
            model=model,
            openai_api_base=base_url,
            openai_api_key=api_key,
            temperature=temperature,
        )

    if engine == "ollama" or "ollama" in str(base_url).lower() or "11434" in str(base_url):
        print("✅ REAL LLM: ChatOllama")
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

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
            print("="*90 + "\n")
        else:
            task = "text-generation"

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
            except ImportError:
                llm = endpoint
        else:
            llm = endpoint

        print(f"✅ REAL LLM: ChatHuggingFace (live HF Inference)")
        return llm

    print("⚠️ MOCK LLM: Unsupported engine → returning None")
    raise ValueError(f"Unsupported engine: {engine}")

# Global
adapter = FociBackendAdapter()