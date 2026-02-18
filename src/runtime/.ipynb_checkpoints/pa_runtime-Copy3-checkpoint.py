"""Foci PA Runtime - LangGraph orchestration for Planner → Coder → Tester loop
Implements the core PA Coordination Scope from project.txt:
- Git-branch isolation per Focus/Task
- Tool-augmented coder with file/git skills
- Measurable success via tester + success_prompt
- Local bus progress signaling
- Model priority fallback (local-first)
"""

import os
import yaml
import hashlib
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent  # fallback if needed

# ── Project imports ──────────────────────────────────────────────────────────
from src.skills.file_skills import write_file, read_file
from src.skills.git_skill import (
    git_commit,
    git_branch,
    git_status,
    git_create_focus_branch,
)
from src.config.local_bus import local_bus  # for progress events
from src.memory.simple_memory import SimpleMemory  # optional deep memory

# ── Config ───────────────────────────────────────────────────────────────────
CONFIG_PATH = Path("config/model_priority.yaml")
with open(CONFIG_PATH) as f:
    MODEL_CONFIG: Dict = yaml.safe_load(f)

PRIORITY_ORDER: List[str] = MODEL_CONFIG.get("priority_order", ["qwen2.5:32b", "llama3.1:70b", "deepseek-chat:free"])
FALLBACK_LOCAL: List[str] = MODEL_CONFIG.get("fallback_local", ["qwen2.5:32b", "llama3.1:8b"])


def create_llm() -> Any:
    """Local-first LLM factory per project.txt.
    Tries OpenRouter free tiers → local Ollama fallback.
    """
    from langchain_openai import ChatOpenAI
    from langchain_ollama import ChatOllama
    from langchain_core.runnables import RunnableLambda

    for model_name in PRIORITY_ORDER:
        try:
            if any(x in model_name.lower() for x in ("openrouter", ":free", "deepseek")):
                return ChatOpenAI(
                    model=model_name,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    temperature=0.0,
                )
            else:
                # Local Ollama
                return ChatOllama(
                    model=model_name,
                    base_url="http://localhost:11434",
                    temperature=0.0,
                )
        except Exception as e:
            print(f"[PA] Model {model_name} unavailable: {e}, trying next...")
            continue

    raise RuntimeError("No LLM available. Start Ollama or set OPENROUTER_API_KEY.")


# ── Tools (wrapped once for all agents) ──────────────────────────────────────
write_file_tool = tool(write_file)
read_file_tool = tool(read_file)
git_commit_tool = tool(git_commit)
git_branch_tool = tool(git_branch)
# git_status_tool = tool(git_status)          # uncomment when tester/planner need it
# git_create_focus_branch_tool = tool(git_create_focus_branch)

ALL_TOOLS = [
    write_file_tool,
    read_file_tool,
    git_commit_tool,
    git_branch_tool,
]


# ── Agent State ──────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    current_role: str                     # "planner" | "coder" | "tester"
    focus_id: str
    focus_branch: str
    coder_consecutive_no_tool: int
    tester_attempts: int
    success: bool
    final_artifact: Optional[str]


# ── Prompts (tight, rule-based per project.txt) ──────────────────────────────
PLANNER_SYSTEM_PROMPT = """You are the decisive Foci Planner.
- Given a user query + Focus manifest, break it into <3 concrete tasks.
- Output ONLY a numbered list of tasks. No yapping.
- End with: "Handoff to coder: [short rationale]" """

CODER_SYSTEM_PROMPT = """You are the Foci Coder (strict mode).
- Use ONLY the provided tools: write_file, read_file, git_commit, git_branch.
- NEVER output code in chat — always use write_file.
- After every file change: git_commit with conventional message.
- When done: output ONLY "Handoff to tester: [short summary]".
- Focus ID and branch are already set — respect them. """

TESTER_SYSTEM_PROMPT = """You are the Foci Tester.
Success prompt: {success_prompt}
- Run verification steps using tools.
- If ALL pass → output "SUCCESS: [evidence]"
- Else → output "FAIL: [what failed] — Handoff to planner"
- Be ruthless. One failure = FAIL. """

# ── Chain factories ─────────────────────────────────────────────────────────
def create_planner_chain(llm: Any) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])
    return prompt | llm


def create_coder_chain(llm: Any) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        ("system", CODER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])
    return prompt | llm.bind_tools(ALL_TOOLS)


def create_tester_chain(llm: Any, success_prompt: str) -> Runnable:
    prompt = ChatPromptTemplate.from_messages([
        ("system", TESTER_SYSTEM_PROMPT.format(success_prompt=success_prompt or "Task completed correctly.")),
        ("placeholder", "{messages}"),
    ])
    return prompt | llm


# ── Nodes ────────────────────────────────────────────────────────────────────
def planner_node(state: AgentState) -> AgentState:
    local_bus.emit("progress", {"role": "planner", "focus_id": state["focus_id"], "status": "thinking"})
    
    llm = create_llm()
    chain = create_planner_chain(llm)
    
    response = chain.invoke({"messages": state["messages"]})
    new_messages = state["messages"] + [response]
    
    return {
        **state,
        "messages": new_messages,
        "current_role": "coder",
        "coder_consecutive_no_tool": 0,
    }


def coder_node(state: AgentState) -> AgentState:
    local_bus.emit("progress", {"role": "coder", "focus_id": state["focus_id"], "status": "coding"})
    
    llm = create_llm()
    chain = create_coder_chain(llm)
    
    response = chain.invoke({"messages": state["messages"]})
    new_messages = state["messages"] + [response]
    
    # Track no-tool stalls for forced handoff (project.txt rule)
    no_tool = not any("tool_calls" in msg.additional_kwargs for msg in [response] if isinstance(msg, AIMessage))
    consecutive = state["coder_consecutive_no_tool"] + (1 if no_tool else 0)
    
    new_state: AgentState = {
        **state,
        "messages": new_messages,
        "coder_consecutive_no_tool": consecutive,
    }
    
    if consecutive >= 3:
        forced = AIMessage(content="Handoff to planner: Coder stalled without tool use — need re-planning.")
        new_state["messages"] = new_state["messages"] + [forced]
        new_state["current_role"] = "planner"
        new_state["coder_consecutive_no_tool"] = 0
    else:
        new_state["current_role"] = "tester"
    
    return new_state


def tester_node(state: AgentState) -> AgentState:
    local_bus.emit("progress", {"role": "tester", "focus_id": state["focus_id"], "status": "verifying"})
    
    # Extract success_prompt from manifest (stored in memory or first message)
    manifest = SimpleMemory.get(f"focus_manifest_{state['focus_id']}", {})
    success_prompt = manifest.get("success_prompt", "Task completed successfully and passes all tests.")
    
    llm = create_llm()
    chain = create_tester_chain(llm, success_prompt)
    
    response = chain.invoke({"messages": state["messages"]})
    new_messages = state["messages"] + [response]
    
    success = "SUCCESS:" in response.content.upper()
    
    new_state: AgentState = {
        **state,
        "messages": new_messages,
        "success": success,
        "tester_attempts": state.get("tester_attempts", 0) + 1,
        "final_artifact": state.get("final_artifact"),
    }
    
    if success:
        local_bus.emit("success", {"focus_id": state["focus_id"], "artifact": "verified"})
        new_state["current_role"] = "done"
    elif new_state["tester_attempts"] >= 3:
        new_state["current_role"] = "planner"  # loop back
    else:
        new_state["current_role"] = "planner"
    
    return new_state


# ── Conditional edge ─────────────────────────────────────────────────────────
def route_after_coder(state: AgentState) -> str:
    return state["current_role"]


def route_after_tester(state: AgentState) -> str:
    if state["success"]:
        return "done"
    return "planner"


# ── Graph builder ────────────────────────────────────────────────────────────
def build_pa_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tester", tester_node)
    
    graph.add_edge(START, "planner")
    
    graph.add_conditional_edges("coder", route_after_coder)
    graph.add_conditional_edges("tester", route_after_tester, {"planner": "planner", "done": END})
    
    return graph


# ── Public API ───────────────────────────────────────────────────────────────
class PARuntime:
    def __init__(self):
        self.graph = build_pa_graph().compile()
        self.memory = SimpleMemory()
    
    def add_task(self, user_query: str, focus_manifest: Optional[Dict] = None) -> str:
        """Start a new task. Returns task_id (focus_id)."""
        focus_id = focus_manifest.get("focus_id") if focus_manifest else hashlib.sha256(user_query.encode()).hexdigest()[:12]
        
        # Create git branch isolation
        branch_name = git_create_focus_branch(focus_id)
        
        # Store manifest for later use by tester
        self.memory.set(f"focus_manifest_{focus_id}", focus_manifest or {})
        
        initial_messages = [HumanMessage(content=user_query)]
        
        # Prepend Focus prompt if present
        if focus_manifest and focus_manifest.get("focus_prompt"):
            focus_msg = HumanMessage(content=f"Focus instructions:\n{focus_manifest['focus_prompt']}")
            initial_messages.insert(0, focus_msg)
        
        state: AgentState = {
            "messages": initial_messages,
            "current_role": "planner",
            "focus_id": focus_id,
            "focus_branch": branch_name,
            "coder_consecutive_no_tool": 0,
            "tester_attempts": 0,
            "success": False,
            "final_artifact": None,
        }
        
        local_bus.emit("task_started", {"focus_id": focus_id, "query": user_query})
        return focus_id, state
    
    def run(self, task_id: str, initial_state: AgentState, max_steps: int = 30) -> AgentState:
        """Execute the graph loop."""
        final_state = initial_state
        for _ in range(max_steps):
            final_state = self.graph.invoke(final_state)
            if final_state.get("current_role") == "done":
                break
        return final_state


# ── Smoke test entrypoint (when run directly) ───────────────────────────────
if __name__ == "__main__":
    runtime = PARuntime()
    focus_manifest = {
        "focus_id": "fast-inverse-sqrt",
        "focus_prompt": "Implement the famous fast inverse square root from Quake III.",
        "success_prompt": "The function returns approximately correct 1/sqrt(x) for x>0 and includes the magic constant comment.",
    }
    
    task_id, init_state = runtime.add_task(
        "Create hello_foci.py that prints 'Foci Swarm Active'",
        focus_manifest
    )
    
    print(f"[PA] Starting task {task_id} on branch {init_state['focus_branch']}")
    result = runtime.run(task_id, init_state)
    
    print(f"[PA] Finished. Success: {result['success']}")
    print("Final messages:")
    for m in result["messages"][-5:]:
        print(f"  {m.type}: {m.content[:200]}")