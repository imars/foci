"""Foci Backend Adapter — Ollama/OpenRouter + Swarm + LangChain compatibility layer
Aligned with project.txt: Local-first inference, graceful fallback, model config.
Supports both Swarm (native) and LangChain (for current Planner/Coder/Tester + LangGraph).
"""

from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml
from pathlib import Path
from typing import Optional

# ── Load config (relative to project root) ───────────────────────────────────
CONFIG_PATH = Path(__file__).parents[2] / "config.yaml"   # works from src/adapters/
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml")                     # fallback

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Set env for Swarm/OpenAI client compatibility
os.environ['OPENAI_BASE_URL'] = config['inference']['base_url']
os.environ['OPENAI_API_KEY'] = config['inference']['api_key']

# ── Core Swarm backend (exactly as you attached) ─────────────────────────────
ollama_client = OpenAI(
    base_url=config['inference']['base_url'],
    api_key=config['inference']['api_key']
)

class FociBackendAdapter:
    """Main adapter class — keeps your original Swarm setup untouched."""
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

# ── LangChain compatibility layer (fixes get_llm import error) ───────────────
def get_llm(temperature: float = 0.0):
    """Returns LangChain ChatOpenAI pointed at the exact same backend as Swarm.
    Used by PlannerAgent / CoderAgent / TesterAgent + pa_runtime.py."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        base_url=config['inference']['base_url'],
        api_key=config['inference']['api_key'],
        model=config['inference']['model'],
        temperature=temperature,
    )

# ── Optional: expose adapter instance for direct Swarm use ───────────────────
adapter = FociBackendAdapter()

# ── Smoke test when run directly ─────────────────────────────────────────────
if __name__ == "__main__":
    print("✅ Adapter loaded successfully")
    print(f"   Model : {config['inference']['model']}")
    print(f"   Base URL: {config['inference']['base_url']}")
    llm = get_llm()
    print(f"   get_llm() works → {type(llm).__name__}")