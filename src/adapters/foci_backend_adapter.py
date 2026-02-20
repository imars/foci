# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Ollama/OpenRouter/HuggingFace + Swarm + LangChain layer
Fully dynamic LLM provider support (zero code changes to switch engines)
FINAL BULLETPROOF NUCLEAR FIX v4: For ALL Llama-Instruct models use task='conversational'
+ wrap with ChatHuggingFace (official LangChain/HF solution for conversational-only models
on providers like hyperbolic). This kills the planner error forever and makes EVERY agent
use real free HF inference with correct chat prompting.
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
model = inference.get('model')

# ── SECURITY: API keys from .env (never commit keys) ───────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

api_key = os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

if not api_key.strip() and engine != 'huggingface':
    print("⚠️ WARNING: OPENROUTER_API_KEY not set in .env")
if not hf_token.strip() and engine == 'huggingface':
    print("⚠️ WARNING: HUGGINGFACEHUB_API_TOKEN not set in .env")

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
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # Hugging Face — ULTIMATE NUCLEAR FIX v4 with ChatHuggingFace wrapper
    if engine == "huggingface":
        if not hf_token.strip():
            print("⚠️ No HUGGINGFACEHUB_API_TOKEN — falling back to mock")
            return None
        try:
            from langchain_huggingface import HuggingFaceEndpoint
        except ImportError:
            print("❌ pip install langchain-huggingface")
            return None

        # FORCE conversational for ALL Llama models
        model_lower = str(model).lower()
        if "llama" in model_lower:
            task = "conversational"
            print("\n" + "="*90)
            print("🔥🔥🔥🔥🔥 ULTIMATE HF LLAMA FIX v4 ACTIVATED 🔥🔥🔥🔥🔥")
            print(f"FORCE task='conversational' + ChatHuggingFace wrapper for model: {model}")
            print("This resolves planner error: 'not supported for task text-generation'")
            print("All agents (planner/coder/tester/executor) now use real free HF Inference")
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

        # Chat wrapper ONLY for Llama-Instruct (makes ChatPromptTemplate work + respects conversational task)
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
        return llm

    # OpenRouter / OpenAI-compatible
    if base_url:
        return ChatOpenAI(
            model=model,
            openai_api_base=base_url,
            openai_api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported engine: {engine}")

# Global
adapter = FociBackendAdapter()
