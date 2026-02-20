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

# ── SECURITY: API keys from .env (never commit keys) ───────────────────────────
# Load .env automatically
try:
    from dotenv import load_dotenv
    load_dotenv()  # looks for .env in project root
except ImportError:
    pass  # graceful — user can install later

api_key = os.getenv("OPENROUTER_API_KEY") or config['inference'].get('api_key') or ""
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""

if not api_key.strip() and config['inference'].get('engine') != 'huggingface':
    print("⚠️ WARNING: OPENROUTER_API_KEY not set in .env — some calls will fail")
if not hf_token.strip() and config['inference'].get('engine') == 'huggingface':
    print("⚠️ WARNING: HUGGINGFACEHUB_API_TOKEN not set in .env — HF calls will fail")

# Env for Swarm + LangChain compatibility (always string)
os.environ['OPENAI_BASE_URL'] = config['inference']['base_url']
os.environ['OPENAI_API_KEY'] = api_key

ollama_client = OpenAI(
    base_url=config['inference']['base_url'],
    api_key=api_key
)

class FociBackendAdapter:
    def __init__(self):
        self.swarm = Swarm(client=ollama_client)
        self.model = config['inference']['model']

    def run_agent(self, agent, messages, context_vars=None):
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
    from langchain_huggingface import HuggingFaceEndpoint

    engine = config['inference'].get('engine', 'openrouter').lower()
    base_url = config['inference']['base_url']
    model = config['inference']['model']

    # Local Ollama → ChatOllama
    if engine == "ollama" or "ollama" in base_url.lower() or "11434" in base_url:
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # Hugging Face free tier → HuggingFaceEndpoint
    if engine == "huggingface":
        if not hf_token.strip():
            print("⚠️ No HUGGINGFACEHUB_API_TOKEN — falling back to mock")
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
    return ChatOpenAI(
        model=model,
        openai_api_base=base_url,
        openai_api_key=api_key,
        temperature=temperature,
    )

# Global
adapter = FociBackendAdapter()