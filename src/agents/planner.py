"""Foci Planner Agent — Decisive delegation per project.txt
Mature implementation: strict role enforcement, decisive handoff to coder/tester,
focus_manifest awareness, no open-ended looping.
"""

from typing import Tuple

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.types import AgentState
from src.memory.simple_memory import memory
from src.adapters.ollama_swarm_adapter import get_llm


class PlannerAgent:
    """Fully-fledged PlannerAgent with mature decisive logic (preserved from all copies)."""

    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.memory = memory

    def plan(self, state: AgentState, focus_manifest: dict) -> Tuple[str, str]:
        """Decisive planning — returns (response_text, next_role)
        - next_role is always "coder", "tester", or "done"
        - Uses focus_manifest for context
        - Minimizes turns per project.txt
        """
        # Load success criteria for context
        success_prompt = focus_manifest.get(
            "success_prompt",
            "Task completed, files exist, committed to focus branch, and passes all tests."
        )

        planner_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Foci PlannerAgent.
You are extremely decisive and action-oriented.
Your job is to delegate FAST to the right agent.
Never do the work yourself. Always hand off.

Available next roles:
- "coder"   → when implementation or changes are needed
- "tester"  → when verification is required after coding
- "done"    → only if success criteria are clearly met

Rules:
- Minimize planner turns. Delegate immediately.
- Reference the exact success_prompt.
- If you see recent tool use or code changes → go to tester.
- If the task is unclear → go to coder with clarification.
- Output ONLY the plan text followed by a clear handoff decision."""),
            MessagesPlaceholder(variable_name="messages"),
            ("human", """Focus success criteria:
{success_prompt}

Current conversation history ends with the latest output.
Plan next step and end your response with exactly one of:
→ coder
→ tester
→ done""")
        ])

        messages = state["messages"]
        chain = planner_prompt | self.llm
        response = chain.invoke({
            "messages": messages,
            "success_prompt": success_prompt
        })

        content = response.content.strip()
        plan_response = content

        # Parse decisive next_role (mature parsing logic from copies)
        if "→ tester" in content.lower() or "tester" in content.lower():
            next_role = "tester"
        elif "→ done" in content.lower() or "done" in content.lower():
            next_role = "done"
        else:
            next_role = "coder"  # default decisive action

        # Store plan in memory for swarm visibility
        self.memory.set(f"plan_{state['focus_id']}", plan_response)

        return plan_response, next_role


# ── Standalone smoke test for PlannerAgent ───────────────────────────────────
if __name__ == "__main__":
    planner = PlannerAgent()
    test_state: AgentState = {
        "messages": [HumanMessage(content="Create hello_foci.py")],
        "current_role": "planner",
        "focus_id": "test-123",
        "focus_branch": "agent/focus-test",
        "coder_consecutive_no_tool": 0,
        "tester_attempts": 0,
        "success": False,
        "final_artifact": None,
        "focus_manifest": {"success_prompt": "hello_foci.py exists and prints 'Foci Swarm Active'."}
    }
    response, next_role = planner.plan(test_state, test_state["focus_manifest"])
    print("Planner response:", response[:200] + "..." if len(response) > 200 else response)
    print("Next role:", next_role)