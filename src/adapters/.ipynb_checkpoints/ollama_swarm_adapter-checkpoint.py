"""Foci Backend Adapter — Ollama/OpenRouter + Swarm + LangChain layer
FINAL FIX: legacy openai_api_base / openai_api_key (resolves sync client error forever)
Aligned with project.txt: local-first inference.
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
    """Bulletproof LLM factory using legacy parameters (fixes OpenRouter sync error)."""
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    base_url = config['inference']['base_url']
    model = config['inference']['model']

    # Local Ollama → ChatOllama
    if "ollama" in base_url.lower() or "11434" in base_url:
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )

    # OpenRouter / custom → ChatOpenAI with legacy params (most reliable)
    return ChatOpenAI(
        model=model,
        openai_api_base=base_url,
        openai_api_key=os.environ['OPENAI_API_KEY'],  # guaranteed string from env
        temperature=temperature,
    )

# Global
adapter = FociBackendAdapter()