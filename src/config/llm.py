# src/config/llm.py
import os
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel


def get_llm(
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> BaseChatModel:
    """Always returns a fully synchronous ChatOpenAI with a plain string API key.

    This is the single source of truth for all agents during MVP stabilization.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.startswith("sk-"):
        raise ValueError(
            "❌ OPENAI_API_KEY environment variable is missing or invalid.\n"
            "   Set it in your shell:\n"
            "       export OPENAI_API_KEY=sk-...\n"
            "   or add it to a .env file in the project root."
        )

    return ChatOpenAI(
        model=model,
        api_key=api_key,          # ← plain str → sync client guaranteed
        temperature=temperature,
        max_tokens=max_tokens,
        request_timeout=60.0,
        # project-wide defaults for stability
    )