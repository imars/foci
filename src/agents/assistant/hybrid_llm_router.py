# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing + evolved intent detection.

Phase 1 Complete (2026-05-09): Added embedding-based agent selector using existing local embedder.
- Fast top-k agent recommendation via cosine similarity (no LLM for selection).
- Enhanced intent_check now returns category + recommended_agent + confidence + proactive_score.
- Hierarchical flow ready for many agents.
- All changes hardware-efficient and cached.

Previous improvements (local routing + cache) preserved.
"""
from typing import Literal, Dict, Any, Optional, List
import json
import hashlib
import numpy as np
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider
from src.observation import call_context

class HybridLLMRouter:
    def __init__(self):
        print("🔀 [HybridRouter] Initializing with embedding agent selector (Phase 1)")
        self.provider = LLMProvider()
        self.remote_llm = self.provider.get_llm(remote=True)
        self.local_llm = self.provider.get_llm(remote=False)
        self.embedder = self.provider.get_embedder()  # Existing local embedder (functioning)
        self.hybrid = True
        self._cache = {}
        self._agent_embeddings = {}  # Pre-computed agent embeddings
        self._load_agent_embeddings()

    def _load_agent_embeddings(self):
        """Load embeddings for all known agents (from registry or config)."""
        # TODO: Replace with actual agent list from src/agents or config
        known_agents = ["planner", "coder", "researcher", "tester", "writer", "analyst", "executor", "learner"]
        for agent in known_agents:
            # Simple description embedding for now; replace with richer agent description
            desc = f"{agent} agent for Foci tasks"
            self._agent_embeddings[agent] = self.embedder.embed_query(desc)

    def _get_cache_key(self, text: str) -> str:
        return hashlib.md5(text.lower().strip().encode()).hexdigest()[:16]

    def select_agent(self, user_input: str, top_k: int = 3) -> Dict:
        """Fast embedding-based agent selection using local embedder.
        Returns top-k agents with similarity scores + proactive boost placeholder.
        """
        cache_key = f"agent_{self._get_cache_key(user_input)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        query_emb = self.embedder.embed_query(user_input)
        scores = []
        for agent, emb in self._agent_embeddings.items():
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
            scores.append((agent, float(sim)))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_agents = scores[:top_k]

        # Basic proactive placeholder (will be enhanced in Phase 2 with memory)
        proactive_score = 0.1  # Boost for recent patterns in future

        result = {
            "recommended_agent": top_agents[0][0],
            "top_k": top_agents,
            "proactive_score": proactive_score,
            "confidence": float(top_agents[0][1])
        }
        self._cache[cache_key] = result
        return result

    def local_intent_route(self, user_input: str) -> Optional[str]:
        """Lightweight local LLM routing (preserved from v1)."""
        cache_key = self._get_cache_key(user_input)
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = f'''Quick routing decision ONLY. No explanation.
Query: "{user_input}"

If the query involves ANY of: memory/summary/update, git/file/run/test/commit/execute/code/tool/system task → "local"
Otherwise (chat, brainstorm, personality, general help) → "remote"

Respond with exactly one word: local or remote'''

        try:
            with call_context(caller="hybrid_router_local"):
                response = self.local_llm.invoke(prompt, temperature=0.0, max_tokens=10, stop=["\n", " "])
            decision = response.content.strip().lower()
            result = "local" if "local" in decision else "remote" if "remote" in decision else None
            self._cache[cache_key] = result
            return result
        except Exception as e:
            print(f"⚠️ [HybridRouter] Local route failed: {e}")
            return None

    def route_node(self, state: Dict[str, Any]) -> Literal["remote", "local", END]:
        messages = state.get("messages", [])
        latest = messages[-1].content if messages else ""
        latest_lower = latest.lower()

        if any(k in latest_lower for k in ["summary", "memory", "rolling", "update_memory"]):
            return "local"
        if any(k in latest_lower for k in ["git", "file", "run", "test", "commit", "execute", "code", "tool"]):
            return "local"

        local_decision = self.local_intent_route(latest)
        if local_decision == "local":
            return "local"
        if local_decision == "remote":
            return "remote"
        return "remote"

    def intent_check(self, user_input: str, use_local: bool = False) -> Dict:
        """Enhanced intent check with agent selection (Phase 1)."""
        agent_result = self.select_agent(user_input)

        prompt = f'''You are Loki. Quick intent check ONLY.
User: "{user_input}"

Classify into EXACTLY one category:
- exploratory_help, idea_development, concrete_build, explicit_focus

Also suggest best agent from: planner, coder, researcher, tester, writer, analyst, executor, learner

Answer with EXACTLY this JSON:
{{"category": "...", "recommended_agent": "...", "confidence": 0.0-1.0, "summary": "..."}}'''

        try:
            with call_context(caller="hybrid_router"):
                response = self.remote_llm.invoke(prompt)
            text = response.content.strip()
            if text.startswith("```json"):
                text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            data = json.loads(text)

            return {
                "category": str(data.get("category", "exploratory_help")).strip(),
                "recommended_agent": agent_result["recommended_agent"],
                "confidence": float(data.get("confidence", agent_result["confidence"])),
                "summary": str(data.get("summary", "")).strip(),
                "proactive_score": agent_result["proactive_score"],
                "top_k_agents": agent_result["top_k"],
                "detected": True
            }
        except Exception as e:
            print(f"⚠️ [HybridRouter] Intent check fallback: {e}")
            return {
                "category": "exploratory_help",
                "recommended_agent": agent_result["recommended_agent"],
                "confidence": 0.0,
                "summary": "",
                "proactive_score": 0.0,
                "top_k_agents": agent_result["top_k"],
                "detected": False
            }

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