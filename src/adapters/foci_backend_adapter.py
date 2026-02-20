# src/adapters/foci_backend_adapter.py
"""Foci Backend Adapter — Ollama/OpenRouter/HuggingFace + Swarm + LangChain layer
Upgraded & renamed for free-tier Hugging Face models (engine: huggingface)
Aligned with project.txt: local-first inference with remote fallbacks.
"""
from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path

# ── Robust config loading (updated for config/ directory) ──────────────────────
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
# Load .env automatically
try:
    from dotenv import load_dotenv
    load_dotenv()  # looks for .env in project root
except ImportError:
    pass  # graceful — user can install later

api_key = os.getenv("OPENROUTER_API_KEY") or inference.get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

if not api_key.strip() and engine != 'huggingface':
    print("⚠️ WARNING: OPENROUTER_API_KEY not set in .env — some calls will fail")
if not hf_token.strip() and engine == 'huggingface':
    print("⚠️ WARNING: HUGGINGFACEHUB_API_TOKEN not set in .env — HF calls will fail")

# Env for Swarm + LangChain compatibility (ONLY for OpenAI-compatible engines)
if base_url and engine in ('openrouter', 'ollama'):
    os.environ['OPENAI_BASE_URL'] = base_url
    os.environ['OPENAI_API_KEY'] = api_key

# Create client only for OpenAI-compatible engines
if engine in ('openrouter', 'ollama') and base_url:
    ollama_client = OpenAI(base_url=base_url, api_key=api_key)
else:
    ollama_client = None  # HF does not use OpenAI client

class FociBackendAdapter:
    def __init__(self):
        self.swarm = Swarm(client=ollama_client) if ollama_client else None
        self.model = model

    def run_agent(self, agent, messages, context_vars=None):
        if not self.swarm:
            raise RuntimeError("Swarm client not available for this engine (use get_llm() for HuggingFace)")
        return self.swarm.run(
            agent=agent,
            messages=messages,
            context_variables=context_vars or {},
            model_override=self.model
        )

def get_llm(temperature: float = 0.0):
    """Bulletproof LLM factory supporting ollama, openrouter, and free-tier Hugging Face."""
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    # Local Ollama → ChatOllama
    if engine == "ollama" or "ollama" in str(base_url).lower() or "11434" in str(base_url):
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # Hugging Face free tier → HuggingFaceEndpoint (lazy import)
    if engine == "huggingface":
        if not hf_token.strip():
            print("⚠️ No HUGGINGFACEHUB_API_TOKEN — falling back to mock")
            return None
        try:
            from langchain_huggingface import HuggingFaceEndpoint
        except ImportError:
            print("❌ langchain-huggingface not installed. Run: pip install langchain-huggingface")
            return None
        return HuggingFaceEndpoint(
            repo_id=model,
            task="text-generation",
            huggingfacehub_api_token=hf_token,
            temperature=temperature,
            max_new_tokens=2048,
            streaming=False,
        )

    # OpenRouter / OpenAI-compatible → ChatOpenAI with legacy params
    if base_url:
        return ChatOpenAI(
            model=model,
            openai_api_base=base_url,
            openai_api_key=api_key,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported engine: {engine} (no base_url)")

# Global
adapter = FociBackendAdapter()