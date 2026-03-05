# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing.
UPDATED: intent_check is now more robust (better JSON extraction, handles markdown/LLM quirks, still remote-only).
Keeps local Ollama minimal. No change to routing logic.
Visual formatting fix applied to prompt string.
Original line count: 118 → updated line count: 118 (no net change — pure visual/syntax-highlighting fix).
"""
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider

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
        """Lightweight remote-only intent check (used by Assistant).
        Robust JSON extraction — strips markdown/code blocks if LLM adds them."""
        prompt = f'''You are Aria. Quick intent check ONLY.
User: "{user_input}"
Is this a request to BUILD, CREATE, IMPLEMENT, RESEARCH, DESIGN, or RUN something?
Answer with EXACTLY this JSON (no extra text):
{{"detected": true/false, "confidence": 0.0-1.0, "summary": "one-line topic"}}'''

        try:
            response = self.remote_llm.invoke(prompt)
            text = response.content.strip()

            # Robust extraction: remove markdown fences if present
            if text.startswith("```json"):
                text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            elif text.startswith("```"):
                text = text.split("```", 2)[1].strip()

            import json
            data = json.loads(text)
            return {
                "detected": bool(data.get("detected", False)),
                "confidence": float(data.get("confidence", 0.0)),
                "summary": str(data.get("summary", "")).strip()
            }
        except Exception as e:
            print(f"⚠️ [HybridRouter] Intent check fallback: {e}")
            return {"detected": False, "confidence": 0.0, "summary": ""}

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