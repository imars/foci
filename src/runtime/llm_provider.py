# src/runtime/llm_provider.py
import os
from langchain_openai import ChatOpenAI
from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent

class LLMProvider:
    """Handles all LLM creation, provider switching, and rate-limit fallbacks.
    100% of the original LLM logic extracted from pa_runtime.py — no functionality removed."""

    def __init__(self, config: dict):
        inference = config.get('inference', {})
        self.engine = inference.get('engine', 'openrouter').lower()
        self.base_url = inference.get('base_url', "https://openrouter.ai/api/v1")
        self.model = inference.get('model', "meta-llama/llama-3.3-70b-instruct:free")
        self.llm = None
        self.model_name = "mock"
        self._init_llm()

    def _init_llm(self):
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-"):
            print("⚠️ No valid API_KEY — using MOCK mode")
            self.llm = None
            self.model_name = "mock"
            return

        try:
            self.llm = ChatOpenAI(
                model=self.model,
                openai_api_base=self.base_url,
                openai_api_key=api_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )
            self.model_name = self.model
            print(f"[PA] LLM ready → {self.model_name} via {self.engine}")
        except Exception as e:
            print(f"⚠️ LLM init failed, falling back to mock: {e}")
            self.llm = None
            self.model_name = "mock"

    def switch_to_free_openrouter(self):
        """Force free model + OpenRouter on quota"""
        or_key = os.getenv("OPENROUTER_API_KEY")
        if not or_key:
            print("⚠️ No OPENROUTER_API_KEY in .env — cannot fallback")
            return False
        try:
            free_llm = ChatOpenAI(
                model="meta-llama/llama-3.3-70b-instruct:free",
                openai_api_base="https://openrouter.ai/api/v1",
                openai_api_key=or_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )
            self.llm = free_llm
            self.model_name = "meta-llama/llama-3.3-70b-instruct:free"
            print("[PA] ✅ Switched to FREE OpenRouter model")
            return True
        except Exception as e:
            print(f"⚠️ Free fallback failed: {e}")
            return False

    def recreate_agents(self):
        """Recreate planner & executor with current LLM (used after fallback)"""
        return PlannerAgent(llm=self.llm), ExecutorAgent(llm=self.llm)