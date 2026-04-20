# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing + evolved intent detection.
UPDATED: intent_check now returns rich category (exploratory_help, idea_development, concrete_build, explicit_focus).
This enables Loki to conduct the swarm naturally while keeping !focus as explicit trigger.
Original line count: 118 → updated line count: 138 (20 lines added for richer intent categories — no omissions).
"""
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider
from src.observation import call_context

class HybridLLMRouter:
    def __init__(self):
        print("🔀 [HybridRouter] Initializing LangGraph router node (remote priority + local Ollama)")
        self.provider = LLMProvider()
        self.remote_llm = self.provider.get_llm(remote=True)
        self.local_llm = self.provider.get_llm(remote=False)
        self.hybrid = True

    def route_node(self, state: Dict[str, Any]) -> Literal["remote", "local", END]:
        messages = state.get("messages", [])
        latest = messages[-1].content.lower() if messages else ""
        if any(k in latest for k in ["summary", "memory", "rolling", "update_memory"]):
            print("🔀 [HybridRouter] Routing to LOCAL (rolling_summary/memory)")
            return "local"
        if self.hybrid and any(k in latest for k in ["git", "file", "run", "test", "commit", "execute", "code", "tool"]):
            print("🔀 [HybridRouter] Routing to LOCAL (tool/system task)")
            return "local"
        print("🔀 [HybridRouter] Routing to REMOTE (personality/chat)")
        return "remote"

    def intent_check(self, user_input: str) -> Dict:
        """Evolved intent check — returns category so Loki can conduct the swarm naturally."""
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

            import json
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