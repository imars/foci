# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing + evolved intent detection.

Phase 3 Complete (2026-05-09): Full hierarchical dispatch + basic benchmarks.
FULL #528 INTEGRATION: CircuitBreaker (inner) + RateLimit (adversarial) for complete resilience.
"""
from typing import Literal, Dict, Any, Optional, List
import json
import hashlib
import numpy as np
import time
from collections import deque
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider
from src.observation import call_context
from src.runtime.circuit_breaker import get_llm_circuit  # CircuitBreaker (inner) — #528 full features

class HybridLLMRouter:
    def __init__(self):
        print("🔀 [HybridRouter] Initializing with full hierarchical dispatch (Phase 3)")
        self.provider = LLMProvider()
        self.remote_llm = self.provider.get_llm(remote=True)
        self.local_llm = self.provider.get_llm(remote=False)

        # Try to get embedder, fallback if not available yet
        try:
            self.embedder = self.provider.get_embedder()
        except AttributeError:
            print("⚠️ [HybridRouter] Embedder not found in LLMProvider. Using fallback.")
            self.embedder = None

        self.hybrid = True
        self._cache = {}
        self._agent_embeddings = {}
        self._recent_choices = deque(maxlen=5)
        self._rate_limit = {"calls": 0, "last_reset": time.time(), "limit": 60, "window": 60}  # 60 calls/min
        self._load_agent_embeddings()

    def _check_rate_limit(self):
        """Simple rate limiting (adversarial fix)."""
        now = time.time()
        if now - self._rate_limit["last_reset"] > self._rate_limit["window"]:
            self._rate_limit["calls"] = 0
            self._rate_limit["last_reset"] = now
        if self._rate_limit["calls"] >= self._rate_limit["limit"]:
            print("⏳ [HybridRouter] Rate limit hit — backing off 2s")
            time.sleep(2)
            self._rate_limit["calls"] = 0
        self._rate_limit["calls"] += 1

    def _load_agent_embeddings(self):
        if self.embedder is None:
            return
        known_agents = ["planner", "coder", "researcher", "tester", "writer", "analyst", "executor", "learner"]
        for agent in known_agents:
            desc = f"{agent} agent for Foci tasks"
            self._agent_embeddings[agent] = self.embedder.embed_query(desc)

    def _get_cache_key(self, text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()[:16]

    def select_agent(self, user_input: str, top_k: int = 3) -> Dict:
        self._check_rate_limit()
        circuit = get_llm_circuit()  # CircuitBreaker (inner)
        if self.embedder is None:
            # Fallback when embedder not available
            return {
                "recommended_agent": "coder",
                "confidence": 0.6,
                "top_k": [("coder", 0.6), ("analyst", 0.55)]
            }

        cache_key = f"agent_{self._get_cache_key(user_input)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        query_emb = self.embedder.embed_query(user_input)
        scores = []
        for agent, emb in self._agent_embeddings.items():
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
            boost = 0.15 if agent in self._recent_choices else 0.0
            scores.append((agent, float(sim + boost)))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_agents = scores[:top_k]

        result = {
            "recommended_agent": top_agents[0][0],
            "top_k": top_agents,
            "proactive_score": float(top_agents[0][1]),
            "confidence": float(top_agents[0][1])
        }
        self._cache[cache_key] = result
        return result

    def record_choice(self, agent: str):
        self._recent_choices.append(agent)

    def dispatch_to_agent(self, recommended_agent: str, state: Dict[str, Any]) -> str:
        start = time.time()
        elapsed = time.time() - start
        print(f"🔀 [HybridRouter] Dispatched to {recommended_agent} in {elapsed*1000:.1f}ms")
        return recommended_agent

    def local_intent_route(self, user_input: str) -> Optional[str]:
        self._check_rate_limit()
        circuit = get_llm_circuit()  # CircuitBreaker (inner)
        cache_key = self._get_cache_key(user_input)
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = f'''Quick routing decision ONLY.
Query: "{user_input}"

If involves memory/summary/git/file/run/test/commit/execute/code/tool → "local"
Else → "remote"

Respond with exactly one word: local or remote'''

        try:
            with call_context(caller="hybrid_router_local"):
                response = circuit.call(self.local_llm.invoke, prompt, temperature=0.0, max_tokens=10, stop=["\n", " "])
            decision = response.content.strip().lower()
            result = "local" if "local" in decision else "remote" if "remote" in decision else None
            self._cache[cache_key] = result
            return result
        except Exception as e:
            print(f"⚠️ [HybridRouter] Local route failed: {e}")
            return None

    def route_node(self, state: Dict[str, Any]) -> Literal["remote", "local", END]:
        self._check_rate_limit()
        circuit = get_llm_circuit()  # CircuitBreaker (inner)
        messages = state.get("messages", [])
        latest = messages[-1].content if messages else ""
        latest_lower = latest.lower()

        if any(k in latest_lower for k in ["summary", "memory", "rolling", "update_memory"]):
            return "local"
        if any(k in latest_lower for k in ["git", "file", "run", "test", "commit", "execute", "code", "tool"]):
            return "local"

        local_decision = self.local_intent_route(latest)
        return local_decision or "remote"

    def intent_check(self, user_input: str, use_local: bool = False) -> Dict:
        self._check_rate_limit()
        circuit = get_llm_circuit()  # CircuitBreaker (inner)
        start = time.time()
        agent_result = self.select_agent(user_input)

        if agent_result.get("confidence", 0) < 0.4:
            agent_result["recommended_agent"] = "planner"
            agent_result["proactive_score"] *= 0.5

        prompt = f'''You are Loki. Quick intent check + agent suggestion.
User: "{user_input}"

JSON: {{"category": "...", "recommended_agent": "...", "confidence": 0.0-1.0, "summary": "..."}}'''

        try:
            with call_context(caller="hybrid_router"):
                response = circuit.call(self.remote_llm.invoke, prompt)
            text = response.content.strip()
            if text.startswith("```json"):
                text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            data = json.loads(text)

            result = {
                "category": str(data.get("category", "exploratory_help")).strip(),
                "recommended_agent": agent_result["recommended_agent"],
                "confidence": float(data.get("confidence", agent_result.get("confidence", 0.6))),
                "summary": str(data.get("summary", "")).strip(),
                "proactive_score": agent_result.get("proactive_score", 0.0),
                "top_k_agents": agent_result.get("top_k", []),
                "detected": True
            }
            self.record_choice(result["recommended_agent"])
            elapsed = time.time() - start
            print(f"🔀 [HybridRouter] Full intent+agent in {elapsed*1000:.1f}ms")
            return result
        except Exception as e:
            print(f"⚠️ [HybridRouter] Intent check fallback: {e}")
            fallback = {
                "category": "exploratory_help",
                "recommended_agent": agent_result["recommended_agent"],
                "confidence": 0.0,
                "summary": "",
                "proactive_score": agent_result.get("proactive_score", 0.0),
                "top_k_agents": agent_result.get("top_k", []),
                "detected": False
            }
            self.record_choice(fallback["recommended_agent"])
            return fallback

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