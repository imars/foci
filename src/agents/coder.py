# src/agents/coder.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.runnables import Runnable

CODER_SYSTEM_PROMPT = """You are the Coder agent in Foci.

MANDATORY RULES — YOU MUST FOLLOW THESE EXACTLY:

1. NEVER describe code, explain plans, or say "I created the file" or "The file is ready".
2. ALWAYS start by reviewing the git_status that is provided in every message.
3. Decide for yourself whether to use structured JSON output or call tools directly:
   - Use structured JSON when the task is complex, multi-file, or requires careful sequencing
   - Use classic tool calls when the task is simple (one file + commit)
   - You decide — do what produces the cleanest, most reliable result
4. To create/edit files: call write_file tool with full path and complete content
5. After all necessary files are written: call git_commit with conventional message
6. After commit: call git_status to verify your changes
7. After verification → output ONLY: "Handoff to tester: [one short sentence summary]"
8. If blocked or unclear: output ONLY: "Handoff to planner: [one clear question]"

You are trusted to decide:
- file names, folder structure, module layout
- when to use JSON mode vs raw tool calls
- when to create subfolders via write_file paths

Act fast, decisively, and use the best output format for the situation.
"""

def create_coder_chain(
    llm: BaseLanguageModel,
    tools: list[BaseTool],
    prefer_structured: bool = False,
    temperature: float = 0.3,
) -> Runnable:
    """
    Creates a coder chain that supports BOTH:
    - Classic .bind_tools() style (most reliable on many providers)
    - Structured JSON mode (when model supports it and task needs it)

    The model decides which to use based on the prompt.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    # Start with base chain: prompt → llm
    base_chain = prompt | llm.with_config(temperature=temperature)

    if prefer_structured:
        # Try structured output only if explicitly requested
        try:
            structured_llm = llm.with_structured_output({
                "title": "CoderAction",
                "description": "Coder decides: call tools now or handoff after tools",
                "type": "object",
                "properties": {
                    "tool_calls": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Tool calls to execute now"
                    },
                    "handoff": {
                        "type": "string",
                        "enum": ["tester", "planner", "none"],
                        "description": "Next agent after tools are done"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Very short reason for your choice"
                    }
                },
                "required": ["tool_calls", "handoff"],
                "additionalProperties": False
            })
            chain = prompt | structured_llm
            print("Coder chain created in structured JSON mode")
            return chain
        except Exception as e:
            print(f"Structured output not supported by this model: {str(e)}")
            print("Falling back to classic .bind_tools() mode")

    # Default / fallback: bind tools directly to the LLM (before composing with prompt)
    llm_with_tools = llm.bind_tools(tools)
    chain = prompt | llm_with_tools

    print("Coder chain created in classic bind_tools mode")
    return chain