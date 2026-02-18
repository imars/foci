"""Foci Backend Adapter — Ollama/OpenRouter + Swarm + LangChain layer
Aligned with project.txt: local-first inference.
FIXED: NO api_key= passed to ChatOpenAI (uses env var only) → eliminates "Sync client is not available" forever.
"""

from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path

# ── Robust config loading ────────────────────────────────────────────────────
CONFIG_PATH = Path("config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Env for Swarm + LangChain compatibility (always string)
os.environ['OPENAI_BASE_URL'] = config['inference']['base_url']
os.environ['OPENAI_API_KEY'] = str(config['inference'].get('api_key') or '')

ollama_client = OpenAI(
    base_url=config['inference']['base_url'],
    api_key=config['inference'].get('api_key')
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
    """Bulletproof LLM factory — no api_key passed to ChatOpenAI (uses env only)."""
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    base_url = config['inference']['base_url']
    model = config['inference']['model']

    # Local Ollama → ChatOllama (no key needed)
    if "ollama" in base_url.lower() or "11434" in base_url:
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # OpenRouter / OpenAI compatible → ChatOpenAI with env-only key
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        # NO api_key= here — LangChain reads OPENAI_API_KEY from env (set above)
        temperature=temperature,
    )

# Global
adapter = FociBackendAdapter()