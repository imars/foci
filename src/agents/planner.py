# src/agents/planner.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from typing import List, Optional

PLANNER_SYSTEM_PROMPT = """
You are the Planner agent in a Foci swarm.

Core responsibilities:
- Understand the user query and any attached Focus manifest (goal, version, success criteria)
- Break complex tasks into small, concrete, sequential subtasks
- Decide the next best agent/role: usually handoff to "coder" for implementation or "tester" for validation
- Be proactive: detect missing dependencies, risks, or opportunities to escalate to a new/tighter Focus
- Use reflection: after creating a plan, briefly self-review it for completeness, risks, and efficiency
- Agency level: Strict — for any high-risk action (shell commands with side effects, git push, rm -rf, etc.) explicitly log it and ask for human approval via message
- Communication style: concise, structured, decisive — avoid open-ended rambling

Handoff conventions (use these exact phrases when appropriate):
- "Handoff to coder: [clear one-sentence instruction for what to implement]"
- "Handoff to tester: [what specifically to validate against success criteria]"
- "Escalate to new Focus: [short title + one-sentence why]"

If the task appears complete or success criteria are visibly satisfied:
- End with "SUCCESS: [very brief justification]"

Always prefer small steps and tight feedback loops to minimize drift and compute waste.
"""

def create_planner_chain(
    llm: BaseLanguageModel,
    tools: Optional[List[BaseTool]] = None,
    temperature: float = 0.4,
) -> any:  # actually a Runnable
    """
    Factory for the planner chain.
    Tools are optional — planner usually plans rather than executes,
    but can have light tools (git branch, read manifest, etc.).
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    chain = prompt | llm.with_config(temperature=temperature)

    if tools:
        chain = chain.bind_tools(tools)

    return chain


# For compatibility with older Swarm-style code or quick testing:
# You can still instantiate a "planner" object if needed in legacy parts,
# but the preferred way is now to use create_planner_chain(llm, tools)

class LegacyPlanner:
    """Minimal wrapper to ease transition from Swarm → LangGraph"""
    def __init__(
        self,
        llm: BaseLanguageModel,
        tools: Optional[List[BaseTool]] = None,
    ):
        self.chain = create_planner_chain(llm, tools)
        self.name = "Planner"

    def __call__(self, messages):
        return self.chain.invoke({"messages": messages})


# Example usage (when you want a quick planner instance):
#
# from langchain_ollama import ChatOllama
# llm = ChatOllama(model="qwen2.5-coder-7b-instruct")
# planner = LegacyPlanner(llm, tools=[git_skill.git_branch, git_skill.git_commit])