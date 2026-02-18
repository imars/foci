"""Foci Planner Agent — Decisive delegation per project.txt (mature version)"""

from typing import Tuple

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Correct direct import (src/types/agent_state.py) ────────────────────────
from src.types.agent_state import AgentState

from src.memory.simple_memory import memory
from src.adapters.ollama_swarm_adapter import get_llm


class PlannerAgent:
    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.memory = memory

    def plan(self, state: AgentState, focus_manifest: dict) -> Tuple[str, str]:
        success_prompt = focus_manifest.get(
            "success_prompt",
            "Task completed, files exist, committed to focus branch, and passes all tests."
        )

        planner_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the decisive Foci PlannerAgent.
Delegate FAST. Never do work yourself.
End your response with exactly one line:
→ coder
→ tester
→ done"""),
            MessagesPlaceholder(variable_name="messages"),
            ("human", f"""Focus success criteria:
{success_prompt}

Current history ends with the latest output.
Decide next step now.""")
        ])

        chain = planner_prompt | self.llm
        response = chain.invoke({"messages": state["messages"]})

        content = response.content.strip()
        if "tester" in content.lower():
            next_role = "tester"
        elif "done" in content.lower():
            next_role = "done"
        else:
            next_role = "coder"

        self.memory.set(f"plan_{state['focus_id']}", content)
        return content, next_role