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

def create_coder_chain(llm: BaseLanguageModel, tools: list[BaseTool]):
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    # Force JSON mode + strict schema
    structured_llm_0 = llm.with_structured_output({
        "title": "CoderAction",
        "description": "Coder must either call tools to implement the task or handoff after tools are used.",
        "type": "object",
        "properties": {
            "tool_calls": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Array of tool calls to execute (write_file, git_commit, etc.)"
            },
            "handoff": {
                "type": "string",
                "enum": ["tester", "planner", "none"],
                "description": "Who to handoff to AFTER tools are called. Use 'none' if more work is needed."
            },
            "reason": {
                "type": "string",
                "description": "Short explanation (only used for debugging, keep brief)"
            }
        },
        "required": ["tool_calls"],  # tool_calls is mandatory unless handoff is used
        "additionalProperties": False
    })

    #return prompt | structured_llm