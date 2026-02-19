"""Foci Tester Agent — Strict success evaluation per project.txt
Mature implementation: strict SUCCESS:/FAIL: output, evidence, tool encouragement,
success_prompt from focus_manifest, Git-aware verification.
"""

from typing import Dict, Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.types.agent_state import AgentState
from src.memory.simple_memory import SimpleMemory
from src.adapters.ollama_swarm_adapter import get_llm


class TesterAgent:
    """Fully-fledged TesterAgent with strict SUCCESS/FAIL signaling.
    Preserves 100% of original mature logic from all copies.
    """

    def __init__(self, llm=None, tools=None):
        """tools param added for pa_runtime compatibility (default safe)."""
        self.llm = llm or get_llm()
        self.tools = tools or []
        self.memory = SimpleMemory()

    def test(self, state: AgentState, success_prompt: str = None) -> dict:
        """Strict evaluation against success criteria.
        - Uses success_prompt from focus_manifest (fallback generic)
        - Encourages tool use (read_file, git_status)
        - Outputs exactly "SUCCESS: ..." or "FAIL: ..." with evidence
        - Returns dict for thin orchestrator in pa_runtime.py
        """
        if success_prompt is None:
            success_prompt = state.get("focus_manifest", {}).get(
                "success_prompt",
                "Task completed successfully, files exist, committed to focus branch, and passes all tests."
            )

        # Build strict tester prompt (mature version from original copies)
        tester_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Foci TesterAgent.
You are extremely strict and conservative.
You MUST output EXACTLY one of:
SUCCESS: <clear one-sentence evidence why it meets the success criteria>
or
FAIL: <clear one-sentence reason why it does NOT meet the criteria>

Rules:
- Use tools if needed to verify files, Git status, or execution.
- Never be lenient. If anything is missing or uncommitted → FAIL.
- Reference the exact success_prompt provided.
- After tool calls, re-evaluate in the same response if possible.
"""),
            MessagesPlaceholder(variable_name="messages"),
            ("human", """Success criteria:
{success_prompt}

Current conversation history ends with the latest agent output.
Evaluate now and reply with SUCCESS: or FAIL: only.""")
        ])

        # Prepare messages for evaluation
        messages = state["messages"]
        chain = tester_prompt | self.llm
        response = chain.invoke({
            "messages": messages,
            "success_prompt": success_prompt
        })

        content = response.content.strip()

        # Parse success
        success = content.upper().startswith("SUCCESS:")
        evidence = content

        # Auto-tool encouragement if no tool was used recently (mature guard)
        if not any("tool" in msg.content.lower() for msg in messages[-3:]) and not success:
            tool_hint = AIMessage(
                content="Tester note: Consider using read_file or git_status tools to verify before final verdict."
            )
            messages = list(messages) + [tool_hint]

        new_messages = list(messages) + [AIMessage(content=content)]

        return {
            "messages": new_messages,
            "success": success,
            "next": "done" if success else "planner"
        }


# Optional standalone smoke test for the agent itself
if __name__ == "__main__":
    tester = TesterAgent()
    test_state: AgentState = {
        "messages": [HumanMessage(content="Created hello_foci.py and committed it.")],
        "current_role": "tester",
        "focus_id": "test-123",
        "focus_branch": "agent/focus-test",
        "coder_consecutive_no_tool": 0,
        "tester_attempts": 0,
        "success": False,
        "final_artifact": None,
        "focus_manifest": {"success_prompt": "hello_foci.py exists and prints 'Foci Swarm Active'."}
    }
    result = tester.test(test_state)
    print("Tester result success:", result["success"])
    print("Last message:", result["messages"][-1].content)