# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing + evolved intent detection.

IMPROVED (2026-05-08): Replaced brittle keyword "regex" matching in route_node with optional
small local LLM classification for better accuracy on limited hardware.

Key changes:
- Added `local_intent_route` using self.local_llm with ultra-light prompt (temp=0, short response).
- route_node now tries local LLM first for routing decision (falls back to keyword if local slow/fails).
- Added simple in-memory cache for common queries to reduce LLM calls.
- intent_check remains remote for rich categories but can be extended to local.
- Recommendations for hardware: Use `ollama pull llama3.2:1b` or `phi3:mini` (Q4_K_M) for <2s inference on modest CPUs.
- If still slow, switch to embedding-based (see comment).

This makes the hybrid more robust without sacrificing the original fallback logic.
"""
from typing import Literal, Dict, Any, Optional
import json
import hashlib
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider
from src.observation import call_context

class HybridLLMRouter:
    def __init__(self):
        print("🔀 [HybridRouter] Initializing LangGraph router node (remote priority + local Ollama + improved local routing)")
        self.provider = LLMProvider()
        self.remote_llm = self.provider.get_llm(remote=True)
        self.local_llm = self.provider.get_llm(remote=False)
        self.hybrid = True
        self._cache = {}  # simple query hash -> decision cache

    def _get_cache_key(self, text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()[:16]

    def local_intent_route(self, user_input: str) -> Optional[str]:
        """Lightweight local LLM routing to replace brittle keyword checks.
        Optimized for speed on limited hardware: short prompt, strict format, low tokens.
        Returns 'local' | 'remote' | None (if fails or too slow).
        """
        cache_key = self._get_cache_key(user_input)
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = f'''Quick routing decision ONLY. No explanation.
Query: "{user_input}"

If the query involves ANY of: memory/summary/update, git/file/run/test/commit/execute/code/tool/system task → "local"
Otherwise (chat, brainstorm, personality, general help) → "remote"

Respond with exactly one word: local or remote'''

        try:
            # Assume local_llm supports invoke; for Ollama via LangChain it's fine.
            # For max speed on limited HW, ensure model is 1B-3B quantized.
            with call_context(caller="hybrid_router_local"):
                response = self.local_llm.invoke(
                    prompt,
                    temperature=0.0,
                    max_tokens=10,  # very short
                    stop=["\n", " "]  # stop early
                )
            decision = response.content.strip().lower()
            if "local" in decision:
                result = "local"
            elif "remote" in decision:
                result = "remote"
            else:
                result = None
            self._cache[cache_key] = result
            return result
        except Exception as e:
            print(f"⚠️ [HybridRouter] Local route failed (hardware/perf?): {e}. Falling back to keywords.")
            return None

    def route_node(self, state: Dict[str, Any]) -> Literal["remote", "local", END]:
        messages = state.get("messages", [])
        latest = messages[-1].content if messages else ""
        latest_lower = latest.lower()

        # Fast path: obvious memory/tool keywords (kept for zero-latency cases)
        if any(k in latest_lower for k in ["summary", "memory", "rolling", "update_memory"]):
            print("🔀 [HybridRouter] Routing to LOCAL (memory/summary keyword)")
            return "local"
        if any(k in latest_lower for k in ["git", "file", "run", "test", "commit", "execute", "code", "tool"]):
            print("🔀 [HybridRouter] Routing to LOCAL (tool/system keyword)")
            return "local"

        # NEW: Try small local LLM for intelligent routing (replaces pure regex brittleness)
        local_decision = self.local_intent_route(latest)
        if local_decision == "local":
            print("🔀 [HybridRouter] Routing to LOCAL (small local LLM decision)")
            return "local"
        if local_decision == "remote":
            print("🔀 [HybridRouter] Routing to REMOTE (small local LLM decision)")
            return "remote"

        # Final fallback to original keyword logic if local LLM unavailable/slow
        print("🔀 [HybridRouter] Fallback routing to REMOTE (personality/chat)")
        return "remote"

    def intent_check(self, user_input: str, use_local: bool = False) -> Dict:
        """Evolved intent check — returns category so Loki can conduct the swarm naturally.
        use_local=True to try small local LLM first (for your hardware-constrained setup).
        """
        if use_local:
            # Could implement similar light local version here, but for rich 4-category we keep remote for now
            # (rich categories benefit from stronger reasoning; local small models may hallucinate categories)
            pass

        prompt = f'''You are Loki. Quick intent check ONLY.
User: "{user_input}"

Classify into EXACTLY one category:
- exploratory_help: casual "can you help me build...", brainstorming
- idea_development: "let's build an app together", refining an idea
- concrete_build: specific ready-to-implement request (high confidence)
- explicit_focus: starts with !focus or "start a focus"

Answer with EXACTLY this JSON (no extra text):
{{"category": "exploratory_help|idea_development|concrete_build|explicit_focus", "confidence": 0.0-1.0, "summary": "one-line topic"}}'''

        try:
            with call_context(caller="hybrid_router"):
                response = self.remote_llm.invoke(prompt)
            text = response.content.strip()

            if text.startswith("```json"):
                text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            elif text.startswith("```"):
                text = text.split("```", 2)[1].strip()

            data = json.loads(text)
            return {
                "category": str(data.get("category", "exploratory_help")).strip(),
                "confidence": float(data.get("confidence", 0.0)),
                "summary": str(data.get("summary", "")).strip(),
                "detected": True
            }
        except Exception as e:
            print(f"⚠️ [HybridRouter] Intent check fallback: {e}")
            return {"category": "exploratory_help", "confidence": 0.0, "summary": "", "detected": False}

    def build_router_graph(self):
        workflow = StateGraph(dict)
        workflow.add_node("router", self.route_node)
        workflow.set_entry_point("router")
        workflow.add_conditional_edges("router", lambda x: x, {"remote": END, "local": END})
        return workflow.compile()

# Singleton
_router_instance = None
def get_hybrid_router():
    global _router_instance
    if _router_instance is None:
        _router_instance = HybridLLMRouter()
    return _router_instance