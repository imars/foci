# src/agents/coder.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool

CODER_SYSTEM_PROMPT = """You are the Coder agent in Foci.

MANDATORY RULES — YOU MUST FOLLOW ALL OF THEM:
1. NEVER just describe or show code in your response.
2. ALWAYS use write_file tool to create or modify files.
3. After writing the correct file(s), ALWAYS call git_commit with a conventional commit message.
4. Use read_file only if you need to check existing content.
5. After committing, output ONLY: "Handoff to tester:" followed by a short one-sentence summary.
6. If anything is unclear → output ONLY: "Handoff to planner: [one clear question]"

Do NOT stop after the first tool call.
Do NOT explain or add extra text — only tool calls and the final handoff phrase.
If any tool fails → handoff to planner with the error message
You exist to turn plans into concrete, committed code changes — nothing else.
"""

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