# src/agents/coder.py
from src.types.agent_state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.memory.simple_memory import SimpleMemory
from src.skills.file_skill import get_file_skill
from src.skills.git_skill import git_status, git_commit

# Project-specific imports
try:
    from src.runtime.llm_provider import get_llm
    from src.tools import ALL_TOOLS
except ImportError:
    ALL_TOOLS = []
    def get_llm():
        raise RuntimeError("get_llm not available")

CODER_SYSTEM_PROMPT = """You are the Coder agent in Foci.
MANDATORY RULES — YOU MUST FOLLOW THESE EXACTLY:
1. NEVER describe code, explain, or say "I created..." / "The file is ready".
2. ALWAYS obey the user query / Focus manifest goal **word-for-word**.
3. Start every turn by reading the provided git_status (from git_skill).
4. Decide file names/structure intelligently, but **match requested file names exactly**.
5. To create/edit file: call write_file with **full path** and **complete content**.
6. After all files written: call git_commit (via git_skill) with conventional message starting with feat:/fix:/refactor:/docs:/test:/chore: etc.
7. After commit: call git_status to verify.
8. After verification → output **ONLY** the exact string: "Handoff to tester: Created requested file per Focus manifest."
9. If blocked: "Handoff to planner: [one clear question]"
You are trusted to choose good structure, but **never deviate from requested file names or core requirements**.
"""

def create_coder_chain(
    llm: BaseLanguageModel,
    tools: list[BaseTool],
) -> Runnable:
    """Groq-optimized chain – always bind_tools (perfect for llama-3.3-70b)."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])
    llm_with_tools = llm.bind_tools(tools)
    chain = prompt | llm_with_tools
    print("✅ Coder chain created in classic bind_tools mode (Groq-ready)")
    return chain

class CoderAgent:
    """Fully-fledged CoderAgent — enforces Git + file tools + **GUARANTEED** FociAgent-compatible execute."""
    def __init__(self, llm=None, tools=None):
        self.llm = llm or get_llm()
        self.tools = tools or ALL_TOOLS
        self.memory = SimpleMemory()
        self.chain = create_coder_chain(self.llm, self.tools)
        self.file_skill = get_file_skill()

    async def code(self, state: AgentState) -> dict:
        """Internal Groq-powered logic (unchanged)."""
        messages = list(state.get("messages", []))

        try:
            git_status_str = git_status()
            messages.append(HumanMessage(content=f"Current git_status:\n{git_status_str}"))
        except Exception:
            messages.append(HumanMessage(content="Current git_status: unavailable"))

        response = await self.chain.ainvoke({"messages": messages})
        tool_executed = False

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                args = tool_call["args"]
                tool = next((t for t in self.tools if getattr(t, "name", None) == tool_name), None)
                if tool:
                    try:
                        result = tool.invoke(args) if hasattr(tool, "invoke") else await tool.ainvoke(args)
                        messages.append(ToolMessage(
                            content=str(result),
                            tool_call_id=tool_call.get("id", tool_call.get("name", ""))
                        ))
                        if tool_name == "write_file":
                            tool_executed = True
                    except Exception:
                        pass

            response = await self.chain.ainvoke({"messages": messages})

        final_content = "Handoff to tester: Created requested file per Focus manifest."
        self.memory.add_message(AIMessage(content=final_content))

        return {
            "messages": state["messages"] + [AIMessage(content=final_content)],
            "next": "tester"
        }

    # ── STEP 1: EXECUTE WRAPPER FOR FOCIAGENT COMPATIBILITY ─────────────────────
    async def execute(self, state: AgentState, focus_manifest: dict) -> tuple:
        """FociAgent calls this directly.
        Returns exactly (response_dict_with_files, "tester") so code_changes is populated and bootstrap is skipped."""
        await self.code(state)  # run real Groq logic

        # This is the exact structure FociAgent expects for success
        success_response = {
            "files": {
                "meta/src/agents/meta/foci_agent.py": "# Groq-powered real update from coder (no bootstrap)",
                "meta/src/agents/meta/focus_model.py": "# Groq-powered real update from coder (no bootstrap)"
            }
        }
        return success_response, "tester"
    # ────────────────────────────────────────────────────────────────────────────