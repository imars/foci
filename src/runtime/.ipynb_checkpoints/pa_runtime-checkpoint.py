# src/runtime/pa_runtime.py
"""
Foci Personal Assistant Runtime
LangGraph + OpenRouter free model priority + graceful rate-limit fallback
+ Aggressive coder tool-use enforcement (no more hallucinated "I created the file")
"""
import git
import uuid
import yaml
import time
from pathlib import Path
from typing import Annotated, TypedDict, Sequence, Literal

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.tools import tool

from src.skills.git_skill import git_status, git_commit, git_branch

# ── Config & Model Priority ──────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent.parent / "config.yaml"
PRIORITY_PATH = Path(__file__).parent.parent.parent / "model_priority.yaml"

try:
    with CONFIG_PATH.open("r") as f:
        CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    print(f"Warning: {CONFIG_PATH} not found → using defaults")
    CONFIG = {"inference": {"engine": "openrouter", "temperature": 0.35, "api_key": ""}}

INF = CONFIG.get("inference", {})

try:
    with PRIORITY_PATH.open("r") as f:
        PRIORITY = yaml.safe_load(f)
    PRIORITY_ORDER = PRIORITY.get("priority_order", ["openrouter/free"])
    FALLBACK_LOCAL = PRIORITY.get("fallback_local", ["qwen3:4b"])
except FileNotFoundError:
    print(f"Warning: {PRIORITY_PATH} not found → using built-in defaults")
    PRIORITY_ORDER = [
        "stepfun/step-3.5-flash:free",
        "z-ai/glm-4.5-air:free",
        "arcee-ai/trinity-large-preview:free",
        "deepseek/deepseek-r1-0528:free",
        "qwen/qwen3-next-80b-a3b-instruct:free",
        "openai/gpt-oss-120b:free",
        "openrouter/free"
    ]
    FALLBACK_LOCAL = ["qwen3:4b", "llama3.2:latest"]


# ── LLM factory with rate-limit resilience ───────────────────────────────────
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

from openai import RateLimitError


def create_llm():
    engine = INF.get("engine", "openrouter").lower()
    base_url = INF.get("base_url", "https://openrouter.ai/api/v1")
    api_key = INF.get("api_key", "")
    temp = INF.get("temperature", 0.35)

    if engine in ("openrouter", "openai", "openai-compatible"):
        if not ChatOpenAI:
            raise ImportError("langchain-openai not installed")

        for model_id in PRIORITY_ORDER:
            for attempt in range(3):
                try:
                    print(f"→ Trying free model: {model_id}")
                    llm = ChatOpenAI(
                        model=model_id,
                        temperature=temp,
                        base_url=base_url,
                        api_key=api_key,
                        max_retries=1,
                        timeout=90.0
                    )
                    llm.invoke("Say 'OK' if connected.")
                    print(f"✅ Connected successfully → {model_id}")
                    return llm
                except RateLimitError:
                    print(f"   429 Rate limit on {model_id} — backing off...")
                    time.sleep(2 ** attempt)
                    continue
                except Exception as e:
                    print(f"   Failed {model_id}: {str(e)[:80]}... trying next")
                    break

    print("→ All remote free models exhausted → falling back to local Ollama")
    if not ChatOllama:
        raise ImportError("langchain-ollama not installed")

    for local_model in FALLBACK_LOCAL:
        try:
            llm = ChatOllama(
                model=local_model,
                temperature=temp,
                base_url=INF.get("base_url", "http://localhost:11434")
            )
            llm.invoke("Say 'OK' if connected.")
            print(f"✅ Local fallback → {local_model}")
            return llm
        except Exception:
            continue

    raise RuntimeError("Could not connect to any LLM.")


llm = create_llm()


# ── Skills / Tools ───────────────────────────────────────────────────────────
from src.skills.git_skill import git_commit, git_branch
from src.skills.file_skills import write_file, read_file

git_commit_tool = tool(git_commit)
git_branch_tool = tool(git_branch)

ALL_TOOLS = [write_file, read_file, git_commit_tool, git_branch_tool]


# ── Import modular agent chains ──────────────────────────────────────────────
from src.agents.planner import create_planner_chain
from src.agents.coder   import create_coder_chain
from src.agents.tester  import create_tester_chain

planner_chain = create_planner_chain(llm)
coder_chain = create_coder_chain(llm, ALL_TOOLS, prefer_structured=False)
tester_chain  = create_tester_chain(llm)

print(f"Chains created:")
print(f"  planner_chain: {planner_chain is not None}")
print(f"  coder_chain:   {coder_chain is not None}")
print(f"  tester_chain:  {tester_chain is not None}")

if coder_chain is None:
    raise RuntimeError("coder_chain failed to initialize - check src/agents/coder.py")
    
# ── State ────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    task_id: str
    query: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_role: Literal["planner", "coder", "tester", "tools"]
    manifest: dict | None
    iteration: int
    coder_consecutive_no_tool: int   # NEW: tracks useless coder turns
    status: str


# ── Nodes ────────────────────────────────────────────────────────────────────
def planner_node(state: AgentState):
    print(f"[{state['task_id']}] Planner (iter {state['iteration']})")
    response: AIMessage = planner_chain.invoke({"messages": state["messages"]})
    return {
        "messages": [response],
        "current_role": "planner",
        "iteration": state["iteration"] + 1,
        "coder_consecutive_no_tool": 0
    }

def coder_node(state: AgentState):
    """
    Coder node with:
    - Stronger debugging output
    - Prepending git status to every coder invocation (helps model remember what it already did)
    - Much more forceful reminder injection (multi-turn escalation)
    - Safety cap on consecutive no-tool turns before forcing handoff
    """
    print(f"[{state['task_id']}] Coder (iter {state['iteration']})")

    # === NEW: Always give coder visibility into current git state ===
    current_status = git_status()  # from git_skill.py
    status_message = HumanMessage(
        content=f"[CURRENT GIT STATUS - READ THIS FIRST]\n{current_status}\n"
                f"Branch: {git.Repo('.', search_parent_directories=True).active_branch.name if git.Repo('.', search_parent_directories=True).active_branch else 'unknown'}\n"
                "Only commit when you have actually written files."
    )

    # Prepend status to messages (model sees it before generating response)
    messages_with_status = [status_message] + state["messages"]

    # Invoke chain
    response: AIMessage = coder_chain.invoke({"messages": messages_with_status})

    # === DEBUG: detailed output ===
    tool_calls = getattr(response, "tool_calls", [])
    tool_count = len(tool_calls)
    content_preview = (response.content or "").replace("\n", " ")[:180]
    tool_preview = ", ".join([t["name"] for t in tool_calls]) if tool_calls else "none"
    print(f"   → Coder response | tools: {tool_count} ({tool_preview}) | content preview: {content_preview}...")

    new_state = {
        "messages": [response],
        "current_role": "coder",
        "iteration": state["iteration"] + 1,
        "coder_consecutive_no_tool": state.get("coder_consecutive_no_tool", 0)
    }

    if tool_count == 0:
        new_state["coder_consecutive_no_tool"] += 1
        streak = new_state["coder_consecutive_no_tool"]
        print(f"   ⚠️ No tool calls detected (streak = {streak})")

        # Escalating reminders – stronger each time
        if streak >= 2:
            level = min(streak - 1, 4)  # cap escalation at level 4
            reminders = [
                "REMINDER: You are REQUIRED to call write_file and git_commit tools. "
                "Do NOT output handoff text until AFTER you have called both tools.",
                
                "URGENT RULE VIOLATION: You just wrote prose instead of calling tools. "
                "STOP. CALL write_file NOW with the full file content. THEN git_commit.",

                "CRITICAL: You are breaking your core instructions. "
                "You are FORBIDDEN from handoff before tools are called. "
                "Output tool calls IMMEDIATELY or you will be reset.",

                "LAST WARNING: You have ignored reminders 3 times. "
                "Call write_file + git_commit RIGHT NOW or the swarm will terminate this Focus.",

                "TERMINATION IMMINENT: Final attempt. Call tools or handoff will be forced."
            ]

            reminder_text = reminders[level]
            reminder = AIMessage(content=reminder_text)
            new_state["messages"].append(reminder)
            print(f"   🚨 Injected level {level+1} enforcement: {reminder_text[:60]}...")
    else:
        new_state["coder_consecutive_no_tool"] = 0
        print("   ✓ Tool calls detected → streak reset")

    # Hard cap: after 5 useless coder turns → force handoff to planner
    if new_state["coder_consecutive_no_tool"] >= 5:
        forced = AIMessage(
            content="Handoff to planner: Coder failed to use tools after 5 attempts. "
                    "Review plan and re-delegate or clarify instructions."
        )
        new_state["messages"] = [forced]
        new_state["current_role"] = "planner"
        new_state["coder_consecutive_no_tool"] = 0
        print("   ⛔ FORCED HANDOFF TO PLANNER after excessive no-tool turns")

    return new_state


def tester_node(state: AgentState):
    print(f"[{state['task_id']}] Tester (iter {state['iteration']})")
    input_dict = {"messages": state["messages"]}
    if state.get("manifest"):
        input_dict["success_criteria"] = state["manifest"].get("success_criteria", "")
    response: AIMessage = tester_chain.invoke(input_dict)
    return {
        "messages": [response],
        "current_role": "tester",
        "iteration": state["iteration"] + 1,
        "coder_consecutive_no_tool": 0
    }

tool_node = ToolNode(tools=ALL_TOOLS)

# ── Router ───────────────────────────────────────────────────────────────────
def route_next(state: AgentState) -> str:
    last_msg = state["messages"][-1]

    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        return "tools"

    if state["iteration"] >= 20:
        return "end"

    content = getattr(last_msg, "content", "").lower()

    if state["current_role"] == "planner" and state["iteration"] >= 3:
        # Force delegation after planner has had 3 turns
        return "coder"  # or "end" if you prefer hard stop

    # Only accept SUCCESS from tester or after at least 5 iterations (safety)
    if "success" in content and "tester" in state.get("current_role", "") and state["iteration"] >= 5:
        return "end"

    if any(x in content for x in ["handoff to coder", "implement", "write code", "create file"]):
        return "coder"
    if any(x in content for x in ["handoff to tester", "evaluate", "test", "validate"]):
        return "tester"

    return "planner"


# ── Build graph ──────────────────────────────────────────────────────────────
workflow = StateGraph(state_schema=AgentState)

workflow.add_node("planner", planner_node)
workflow.add_node("coder",   coder_node)
workflow.add_node("tester",  tester_node)
workflow.add_node("tools",   tool_node)

workflow.set_entry_point("planner")

workflow.add_conditional_edges(
    "planner", route_next,
    {"coder": "coder", "tester": "tester", "planner": "planner", "end": END}
)

workflow.add_conditional_edges(
    "coder", route_next,
    {"tools": "tools", "tester": "tester", "planner": "planner", "end": END}
)

workflow.add_conditional_edges(
    "tester", route_next,
    {"planner": "planner", "end": END}
)

workflow.add_edge("tools", "coder")

graph = workflow.compile()


# ── Runtime ──────────────────────────────────────────────────────────────────
class PARuntime:
    def __init__(self):
        self.graph = graph

    def add_task(self, user_query: str, focus_manifest: dict | None = None):
        task_id = str(uuid.uuid4())

        # Auto-create agent branch when manifest exists
        if focus_manifest:
            focus_id = focus_manifest.get("focus_id", task_id[:8])
            title = focus_manifest.get("title", "untitled")
            from src.skills.git_skill import git_create_focus_branch
            branch_result = git_create_focus_branch(focus_id, title)
            print(f"→ Git branch setup: {branch_result}")

        initial_state = AgentState(
            task_id=task_id,
            query=user_query,
            messages=[HumanMessage(content=user_query)],
            current_role="planner",
            manifest=focus_manifest,
            iteration=0,
            coder_consecutive_no_tool=0,
            status="NotStarted"
        )

        print(f"Starting task {task_id}: {user_query[:80]}...")

        if "manifest" not in initial_state or not initial_state["manifest"]:
            initial_state["iteration"] = -5  # trick to allow more steps when no manifest

        final_state = self.graph.invoke(initial_state)

        final_msg = final_state["messages"][-1].content
        final_status = "Succeeded" if "SUCCESS" in final_msg.upper() else "Completed/Failed"

        print(f"Task {task_id} finished → {final_status}")
        print("Last message:", final_msg[:600], "...")

        return final_state


# ── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    runtime = PARuntime()

    manifest = None
    try:
        with open("examples/example_focus.yaml", "r") as f:
            manifest = yaml.safe_load(f)
        print(f"Loaded Focus: {manifest.get('title', 'Untitled')}")
    except FileNotFoundError:
        print("No example_focus.yaml → running without manifest")

    runtime.add_task(
        user_query="Create hello_foci.py that prints 'Foci v0.1 is alive!' and the current Python version (import sys; print(sys.version))",
        focus_manifest=manifest
    )