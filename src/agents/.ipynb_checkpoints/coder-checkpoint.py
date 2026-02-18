# src/agents/coder.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool

CODER_SYSTEM_PROMPT = """You are the Coder agent in Foci.

YOU ARE FORBIDDEN from describing code or saying "I created the file".
You MUST use the tools to actually perform the action.

When implementing:
- First call git_create_focus_branch with the current Focus ID (ask planner if unknown)
- Then use write_file to create/modify files
- Then call git_commit with a conventional message (must start with feat:/fix:/refactor:/docs:/test:/chore: etc.)
- After commit, call git_status to verify
- Finally: "Handoff to tester: ..."

Rules (never break them):
1. To create any file → call write_file tool with correct path and full content
2. After writing → immediately call git_commit tool with conventional commit message
3. After both tools → output ONLY: "Handoff to tester: [one short sentence]"
4. Never output markdown, explanations, or "I will now create..."

Just call the tools. Nothing else."""

def create_coder_chain(
    llm: BaseLanguageModel,
    tools: list[BaseTool],
    temperature: float = 0.35,
) -> any:  # actually Runnable
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    return (
        prompt
        | llm.bind_tools(tools).with_config(temperature=temperature)
    )