"""Foci PA Runtime - LangGraph orchestration for Planner → Coder → Tester loop
Implements the core PA Coordination Scope from project.txt.
NOW THIN ORCHESTRATOR ONLY — delegates to modular *Agent classes.
"""

import os
import yaml
import hashlib
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ── Project imports ──────────────────────────────────────────────────────────
from src.skills.file_skills import write_file, read_file
from src.skills.git_skill import (
    git_commit, git_branch, git_status, git_create_focus_branch,
)
from src.config.local_bus import local_bus
from src.memory.simple_memory import memory   # singleton
from src.types import AgentState

# ── Modular Agents ───────────────────────────────────────────────────────────
from src.agents.planner import PlannerAgent
from src.agents.coder import CoderAgent
from src.agents.tester import TesterAgent

# ── Config & LLM ─────────────────────────────────────────────────────────────
CONFIG_PATH = Path("config/model_priority.yaml")
with open(CONFIG_PATH) as f:
    MODEL_CONFIG: Dict = yaml.safe_load(f)
PRIORITY_ORDER: List[str] = MODEL_CONFIG.get("priority_order", ["qwen2.5:32b", "llama3.1:70b", "deepseek-chat:free"])

def create_llm(temperature: float = 0.0):
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama
    for model_name in PRIORITY_ORDER:
        try:
            if any(x in model_name.lower() for x in (":free", "deepseek", "openrouter")):
                clean_name = model_name.replace(":free", "")
                return ChatOpenAI(
                    model=clean_name,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    temperature=temperature,
                )
            else:
                return ChatOllama(
                    model=model_name,
                    base_url="http://localhost:11434",
                    temperature=temperature,
                )
        except Exception as e:
            print(f"[PA] Model {model_name} unavailable: {e}, trying next...")
            continue
    raise RuntimeError("No LLM available.")

# ── Shared tools ─────────────────────────────────────────────────────────────
CODER_TOOLS = [
    tool(write_file), tool(read_file),
    tool(git_commit), tool(git_branch), tool(git_status),
]
TESTER_TOOLS = [tool(read_file), tool(git_status)]

# ── PARuntime (thin orchestrator) ────────────────────────────────────────────
class PARuntime:
    def __init__(self):
        self.llm = create_llm()
        self.planner = PlannerAgent(llm=self.llm)
        self.coder = CoderAgent(llm=self.llm, tools=CODER_TOOLS)
        self.tester = TesterAgent(llm=self.llm, tools=TESTER_TOOLS)
        self.graph = self._build_pa_graph().compile()
        self.memory = memory  # singleton

    def _build_pa_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        graph.add_node("planner", self.planner_node)
        graph.add_node("coder", self.coder_node)
        graph.add_node("tester", self.tester_node)

        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", lambda s: s["current_role"])
        graph.add_conditional_edges("coder", lambda s: s["current_role"])
        graph.add_conditional_edges("tester", lambda s: s["current_role"] if not s.get("success") else END)

        return graph

    # ── Instance methods (fixes NameError) ───────────────────────────────────
    def planner_node(self, state: AgentState) -> AgentState:
        local_bus.emit("progress", {"role": "planner", "focus_id": state["focus_id"], "status": "thinking"})
        focus_manifest = state.get("focus_manifest", {})
        response, next_role = self.planner.plan(state, focus_manifest=focus_manifest)
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=response)],
            "current_role": next_role,
            "coder_consecutive_no_tool": 0,
        }

    def coder_node(self, state: AgentState) -> AgentState:
        local_bus.emit("progress", {"role": "coder", "focus_id": state["focus_id"], "status": "coding"})
        result = self.coder.code(state)
        new_messages = result["messages"]
        next_role = result.get("next", "planner")
        consecutive = state["coder_consecutive_no_tool"] + (0 if next_role == "tester" else 1)

        new_state: AgentState = {
            **state,
            "messages": new_messages,
            "coder_consecutive_no_tool": consecutive,
            "current_role": next_role,
        }
        if consecutive >= 3:
            stalled = AIMessage(content="Handoff to planner: Coder stalled — re-planning needed.")
            new_state["messages"] = new_messages + [stalled]
            new_state["current_role"] = "planner"
            new_state["coder_consecutive_no_tool"] = 0
        return new_state

    def tester_node(self, state: AgentState) -> AgentState:
        local_bus.emit("progress", {"role": "tester", "focus_id": state["focus_id"], "status": "verifying"})
        manifest = self.memory.get(f"focus_manifest_{state['focus_id']}", {})
        result = self.tester.test(state, success_prompt=manifest.get("success_prompt"))
        new_messages = result["messages"]
        success = result.get("success", False)

        new_state: AgentState = {
            **state,
            "messages": new_messages,
            "success": success,
            "tester_attempts": state.get("tester_attempts", 0) + 1,
            "final_artifact": state["focus_id"] if success else state.get("final_artifact"),
            "current_role": "done" if success else "planner",
        }
        if success:
            local_bus.emit("success", {"focus_id": state["focus_id"], "artifact": "verified"})
        return new_state

    # ── Public API ───────────────────────────────────────────────────────────
    def add_task(self, user_query: str, focus_manifest: Optional[Dict] = None) -> tuple[str, AgentState]:
        focus_id = (focus_manifest or {}).get("focus_id") or hashlib.sha256(user_query.encode()).hexdigest()[:12]
        branch_name = git_create_focus_branch(focus_id)  # now idempotent

        self.memory.set(f"focus_manifest_{focus_id}", focus_manifest or {})

        initial_messages = [HumanMessage(content=user_query or "Implement the focus as described in the manifest.")]
        if focus_manifest and focus_manifest.get("focus_prompt"):
            initial_messages.insert(0, HumanMessage(content=f"Focus instructions:\n{focus_manifest['focus_prompt']}"))

        state: AgentState = {
            "messages": initial_messages,
            "current_role": "planner",
            "focus_id": focus_id,
            "focus_branch": branch_name,
            "coder_consecutive_no_tool": 0,
            "tester_attempts": 0,
            "success": False,
            "final_artifact": None,
            "focus_manifest": focus_manifest or {},
        }
        local_bus.emit("task_started", {"focus_id": focus_id, "query": user_query})
        return focus_id, state

    def run(self, initial_state: AgentState, max_steps: int = 50) -> AgentState:
        config = {"recursion_limit": max_steps * 8}
        return self.graph.invoke(initial_state, config)


# ── Smoke test entrypoint ────────────────────────────────────────────────────
if __name__ == "__main__":
    runtime = PARuntime()
    # (main.py calls this)
    pass