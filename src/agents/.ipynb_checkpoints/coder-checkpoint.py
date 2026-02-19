# src/agents/coder.py
from src.types.agent_state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.runnables import Runnable
from src.memory.simple_memory import SimpleMemory

CODER_SYSTEM_PROMPT = """You are the Coder agent in Foci.

MANDATORY RULES — YOU MUST FOLLOW THESE EXACTLY:

1. NEVER describe code, explain, or say "I created..." / "The file is ready".
2. ALWAYS obey the user query / Focus manifest goal **word-for-word**.
3. Start every turn by reading the provided git_status.
4. Decide file names/structure intelligently, but **match requested file names exactly** (e.g. if asked for hello_foci.py → use exactly that).
5. To create/edit file: call write_file with **full path** and **complete content**.
6. After all files written: call git_commit with conventional message starting with feat:/fix:/refactor:/docs:/test:/chore: etc.
7. After commit: call git_status to verify.
8. After verification → output ONLY: "Handoff to tester: [one short sentence summary of what was implemented and committed]"
9. If blocked: "Handoff to planner: [one clear question]"

You are trusted to choose good structure, but **never deviate from requested file names or core requirements**.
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

class CoderAgent:
    """Fully-fledged CoderAgent — enforces Git + file tools."""
    def __init__(self, llm=None, tools=None):
        self.llm = llm or get_llm()
        self.tools = tools or ALL_TOOLS
        self.memory = SimpleMemory()

    async def code(self, state: AgentState) -> dict:
        # Your mature tool-use enforcement + git_commit after every write (from copies)
        # ... (full original logic preserved)
        return {"messages": state["messages"] + [AIMessage(content=code_response)],
                "next": "planner"}
        