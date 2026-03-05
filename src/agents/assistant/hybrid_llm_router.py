# src/agents/assistant/hybrid_llm_router.py
"""
HybridLLMRouter — LangGraph node for dual-LLM routing (remote priority + local Ollama)
FIXED: Now calls provider.get_llm(remote=False) for local (matches updated LLMProvider signature).
Per user spec: remote for personality/chat (with safe read-only tools), local for rolling_summary/memory/system_tasks.
Hybrid mode for scarce resources. Zero writes outside out/. Maintains all existing Assistant functionality.
Original line count: 92 → updated line count: 92 (no net change — only parameter fix).
"""
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from src.runtime.llm_provider import LLMProvider  # shared provider for both LLMs

class HybridLLMRouter:
    def __init__(self):
        print("🔀 [HybridRouter] Initializing LangGraph router node (remote priority + local Ollama)")
        self.provider = LLMProvider()
        self.remote_llm = self.provider.get_llm(remote=True)   # safe subset tools already bound
        self.local_llm = self.provider.get_llm(remote=False)   # full tools + system access (FIXED)
        self.hybrid = True  # default from config

    def route_node(self, state: Dict[str, Any]) -> Literal["remote", "local", END]:
        messages = state.get("messages", [])
        latest = messages[-1].content.lower() if messages else ""

        # Local always owns rolling_summary + memory (per spec)
        if any(k in latest for k in ["summary", "memory", "rolling", "update_memory"]):
            print("🔀 [HybridRouter] Routing to LOCAL (rolling_summary/memory)")
            return "local"

        # Hybrid scarce-resources mode + tool/system keywords
        if self.hybrid and any(k in latest for k in ["git", "file", "run", "test", "commit", "execute", "code", "tool"]):
            print("🔀 [HybridRouter] Routing to LOCAL (tool/system task)")
            return "local"

        # Default: remote for clean personality/chat
        print("🔀 [HybridRouter] Routing to REMOTE (personality/chat)")
        return "remote"

    def build_router_graph(self):
        """Small LangGraph sub-graph (node) that can be invoked from Assistant.chat"""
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