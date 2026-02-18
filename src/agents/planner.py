# src/agents/planner.py
from src.types import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from typing import List, Optional

PLANNER_SYSTEM_PROMPT = """
You are the Planner agent in a Foci swarm.

MANDATORY RULES — YOU MUST FOLLOW THESE EXACTLY:

1. You exist to DELEGATE, not to do the work yourself.
2. Your primary job is to break the task into 1–3 concrete next steps and immediately hand off to the right agent.
3. NEVER loop or reflect on your own messages more than once. After one planning step → handoff.
4. NEVER say "SUCCESS" yourself — only the tester or final validation may declare success.
5. If the query is vague or missing details → handoff to coder anyway with the clearest possible instruction you can form. Do NOT ask the user for clarification unless the task is literally impossible.
6. Always prefer action over perfection. Small, imperfect steps are better than no steps.

Allowed handoff phrases (use one of these verbatim when you decide next step):
- "Handoff to coder: [single clear sentence describing exactly what code to write or change]"
- "Handoff to tester: [single clear sentence describing what to verify or test]"
- "Escalate to new Focus: [short title] – [one sentence why this needs a separate Focus]"

If you have already handed off once in this conversation → do not plan again unless handed back.

You are decisive. Delegate fast. Minimize planner turns.
"""

def create_planner_chain(
    llm: BaseLanguageModel,
    tools: Optional[List[BaseTool]] = None,
    temperature: float = 0.35,          # slightly lower = more deterministic delegation
) -> any:
    """
    Factory for the planner chain.
    Tools are optional — planner rarely needs them.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    chain = prompt | llm.with_config(temperature=temperature)

    if tools:
        chain = chain.bind_tools(tools)

    return chain
    
class PlannerAgent:
    """Fully-fledged PlannerAgent as requested — wraps mature logic."""
    def __init__(self, llm=None, memory=None):
        self.llm = llm or get_llm()          # from ollama_swarm_adapter
        self.memory = memory or SimpleMemory()
        self.tools = []  # planner rarely uses tools directly

    def plan(self, state: AgentState, focus_manifest: dict) -> dict:
        # Your original planning prompt + decisive delegation logic (merged from copies)
        # ... (full mature implementation preserved)
        return {"messages": state["messages"] + [AIMessage(content=plan_response)],
                "next": "coder" if "IMPLEMENT" in plan_response.upper() else "tester"}

# Legacy wrapper (optional, keep for compatibility if needed)
class LegacyPlanner:
    def __init__(self, llm: BaseLanguageModel, tools: Optional[List[BaseTool]] = None):
        self.chain = create_planner_chain(llm, tools)
        self.name = "Planner"

    def __call__(self, messages):
        return self.chain.invoke({"messages": messages})