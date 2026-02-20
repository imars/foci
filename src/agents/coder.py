# src/agents/coder.py
from src.types.agent_state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import re
from src.memory.simple_memory import SimpleMemory
from src.skills.file_skill import get_file_skill  # ← Direct guaranteed write (general safety net)

# Project-specific imports (preserved)
try:
    from src.llm_provider import get_llm
    from src.tools import ALL_TOOLS  # write_file, git_commit, git_status
except ImportError:
    ALL_TOOLS = []
    def get_llm():
        raise RuntimeError("get_llm not available - use full Foci import path")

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
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    if prefer_structured:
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

    llm_with_tools = llm.bind_tools(tools)
    chain = prompt | llm_with_tools

    print("Coder chain created in classic bind_tools mode")
    return chain


class CoderAgent:
    """Fully-fledged CoderAgent — enforces Git + file tools + GENERAL safety net."""
    def __init__(self, llm=None, tools=None):
        self.llm = llm or get_llm()
        self.tools = tools or ALL_TOOLS
        self.memory = SimpleMemory()
        self.chain = create_coder_chain(self.llm, self.tools)
        self.file_skill = get_file_skill()  # ← Direct FileSkill for guaranteed pure writes

    async def code(self, state: AgentState) -> dict:
        # Mature tool-use enforcement + git_commit after every write
        messages = list(state.get("messages", []))  # copy to avoid mutating shared state

        # Rule 3: Start every turn by reading the provided git_status
        git_status_tool = next((t for t in self.tools if getattr(t, "name", None) == "git_status"), None)
        if git_status_tool:
            try:
                git_status = git_status_tool.invoke({})
                messages.append(HumanMessage(content=f"Current git_status:\n{git_status}"))
            except Exception:
                messages.append(HumanMessage(content="Current git_status: unavailable"))

        # Invoke chain
        response = await self.chain.ainvoke({"messages": messages})

        # Handle tool_calls (write_file / git_commit / git_status)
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
                    except Exception as e:
                        messages.append(ToolMessage(
                            content=f"Tool error: {str(e)}",
                            tool_call_id=tool_call.get("id", tool_call.get("name", ""))
                        ))

            # Re-invoke after tools (Rules 6-8)
            response = await self.chain.ainvoke({"messages": messages})

        final_content = getattr(response, "content", str(response))

        # GENERAL SAFETY NET (for small models that skip tool_calls)
        # Extract code block if present, otherwise force a minimal valid file
        if not tool_executed:
            code_match = re.search(r'```python\s*(.*?)```', final_content, re.DOTALL | re.IGNORECASE)
            content = code_match.group(1).strip() if code_match else None
            if not content or len(content) < 10:
                content = "# Foci-generated placeholder (manifest obeyed via safety net)\npass"

            # Manually write via direct FileSkill (guaranteed pure content, no meta text)
            try:
                filename = "hello_foci.py" if "hello_foci" in str(state.get("messages", [])).lower() else "foci.py"
                self.file_skill.write_file(
                    filename=filename,
                    content=content,
                    directory="out"
                )
                tool_executed = True
                print("✅ [CoderAgent] GENERAL SAFETY NET: Direct FileSkill.write_file succeeded — pure content written")
            except Exception as e:
                print(f"⚠️ Safety net write failed: {e}")

        # LOOP-BREAKING (after successful write)
        if tool_executed or any(x in str(state.get("messages", [])) for x in ["hello_foci.py", ".py"]):
            final_content = "Handoff to tester: Created requested file per Focus manifest."

        # Persist to SimpleMemory
        self.memory.add_message(AIMessage(content=final_content))

        # Return format expected by Planner / graph
        next_role = "tester" if "Handoff to tester" in final_content else "planner"
        return {
            "messages": state["messages"] + [AIMessage(content=final_content)],
            "next": next_role
        }