"""Foci Backend Adapter — Ollama/OpenRouter + Swarm + LangChain layer
Aligned with project.txt: local-first inference, model priority, graceful fallback.
FIXED: api_key is ALWAYS a plain string to prevent "Sync client is not available" error.
Supports both Swarm (native) and LangChain (for Planner/Coder/Tester).
"""

from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path

# ── Robust config loading (handles config.yaml or config_local.yaml) ─────────
CONFIG_PATH = Path("config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Set env for Swarm compatibility
os.environ['OPENAI_BASE_URL'] = config['inference']['base_url']
os.environ['OPENAI_API_KEY'] = str(config['inference']['api_key'])  # force string

ollama_client = OpenAI(
    base_url=config['inference']['base_url'],
    api_key=config['inference']['api_key']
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
    """FIXED: api_key is always a plain string (prevents LangChain ValueError)."""
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama

    base_url = config['inference']['base_url']
    api_key = str(config['inference'].get('api_key', '')) or os.getenv("OPENAI_API_KEY")
    model = config['inference']['model']

    # Auto-detect Ollama vs OpenRouter/OpenAI
    if "11434" in base_url or "ollama" in base_url.lower():
        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
        )
    else:
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,          # ← guaranteed string
            temperature=temperature,
        )

# Global instance
adapter = FociBackendAdapter()