# src/runtime/pa_runtime.py
import uuid
import yaml
import time
from pathlib import Path
from typing import Annotated, TypedDict, Sequence, Literal, Dict, Any, List

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.tools import tool, StructuredTool
from langchain_core.language_models import BaseLanguageModel

# Correct rate-limit import
from openai import RateLimitError as OpenAIRateLimitError

# Conditional LLM imports
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

from src.memory.simple_memory import SimpleMemory


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent.parent / "config.yaml"
try:
    with CONFIG_PATH.open("r") as f:
        CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    CONFIG = {"inference": {"temperature": 0.35}}

INF = CONFIG.get("inference", {})


# ─────────────────────────────────────────────────────────────────────────────
# LLM MANAGER
# ─────────────────────────────────────────────────────────────────────────────
class LLMManager:
    def __init__(self):
        priority_path = Path(__file__).parent.parent.parent / "config/model_priority.yaml"
        fallback_path = Path(__file__).parent.parent.parent / "model_priority.yaml"

        loaded = False
        for p in [priority_path, fallback_path]:
            if p.is_file():
                try:
                    with p.open("r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                    self.providers: List[Dict[str, Any]] = data.get("providers", [])
                    if self.providers:
                        loaded = True
                        print(f"Loaded model priority from {p}")
                        break
                except Exception as e:
                    print(f"Error reading {p}: {e}")

        if not loaded or not self.providers:
            print("No model_priority.yaml found → using strong defaults")
            self.providers = [
                {"engine": "openrouter", "model": "stepfun/step-3.5-flash:free", "base_url": "https://openrouter.ai/api/v1", "api_key": INF.get("api_key"), "limits": {"rpm": 30, "rpd": 200}},
                {"engine": "openrouter", "model": "z-ai/glm-4.5-air:free", "base_url": "https://openrouter.ai/api/v1", "api_key": INF.get("api_key"), "limits": {"rpm": 30, "rpd": 200}},
                {"engine": "ollama", "model": "qwen3:4b", "base_url": "http://localhost:11434", "limits": {"infinite": True}},
            ]

        self.current_idx = 0
        self.llms: Dict[str, BaseLanguageModel] = {}
        self.usage: Dict[str, Dict] = {}
        self.memory = SimpleMemory(path='data/llm_usage.json')
        self._load_usage()

        print("Model priority order:")
        for i, p in enumerate(self.providers):
            print(f"  {i+1}. {p['engine']}:{p['model']}")

    def _provider_key(self, p): return f"{p['engine']}:{p['model']}"
    def _load_usage(self): self.usage = self.memory.retrieve('llm_usage') or {}
    def _save_usage(self): self.memory.store('llm_usage', self.usage)

    def _create_llm(self, p):
        key = self._provider_key(p)
        if key in self.llms: return self.llms[key]

        engine = p['engine'].lower()
        if engine == "ollama":
            llm = ChatOllama(model=p['model'], temperature=INF.get("temperature", 0.35), base_url=p.get("base_url"))
        else:
            llm = ChatOpenAI(
                model=p['model'],
                temperature=INF.get("temperature", 0.35),
                base_url=p.get("base_url"),
                api_key=p.get("api_key"),
                max_retries=3,
                timeout=90
            )
        self.llms[key] = llm
        return llm

    def _create_llm_with_priority():
        priority_path = Path(__file__).parent.parent.parent / "model_priority.yaml"
        
        try:
            with priority_path.open("r") as f:
                prio = yaml.safe_load(f)
            candidates = prio.get("priority_order", [])
        except FileNotFoundError:
            candidates = ["openai/gpt-oss-120b:free", "stepfun/step-3.5-flash:free"]
    
        for model_id in candidates:
            try:
                # Override model in config temporarily
                temp_inf = INF.copy()
                temp_inf["model"] = model_id
                
                # Reuse existing factory logic
                if "ollama" in model_id.lower():
                    # ... handle local
                    return ChatOllama(model=model_id, ...)
                else:
                    # remote
                    client = ChatOpenAI(
                        model=model_id,
                        temperature=INF.get("temperature", 0.35),
                        base_url=INF["base_url"],
                        api_key=INF["api_key"],
                        max_retries=2,
                        timeout=60.0
                    )
                    # Quick ping test
                    client.invoke("Say 'OK' if connected.")
                    print(f"→ Successfully connected to free model: {model_id}")
                    return client
                    
            except Exception as e:
                print(f"→ Failed {model_id}: {str(e)[:80]}... trying next")
                continue
        
        # Ultimate fallback
        print("→ All remote free models failed → falling back to local Ollama")
        return ChatOllama(model="qwen3:4b", temperature=0.35, base_url="http://localhost:11434")

    def get_llm(self):
        for _ in range(len(self.providers)):
            return self._create_llm_with_priority(self.providers[self.current_idx])
        raise RuntimeError("No usable provider")

    def _switch(self):
        self.current_idx = (self.current_idx + 1) % len(self.providers)
        print(f"→ Switched to {self.providers[self.current_idx]['model']}")

    def invoke_safe(self, chain, input_data, max_retries=3):
        backoff = 1
        for _ in range(max_retries):
            try:
                return chain.invoke(input_data)
            except OpenAIRateLimitError as e:
                print(f"Rate limit hit: {e} → waiting {backoff}s then switching")
                time.sleep(backoff)
                backoff *= 2
                self._switch()
            except Exception as e:
                print(f"LLM error: {e} → switching")
                self._switch()
        raise RuntimeError("All providers failed")


manager = LLMManager()


# ─────────────────────────────────────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────────────────────────────────────
from src.skills.git_skill import git_commit, git_branch

@tool
def write_file(path: str, content: str) -> str:
    """Write content to the given file path (overwrites if exists)."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"✓ Wrote {len(content)} chars to {path}"
    except Exception as e:
        return f"✗ Write error: {e}"

@tool
def read_file(path: str) -> str:
    """Read and return the entire content of a file."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as e:
        return f"✗ Read error: {e}"

# Use StructuredTool for git functions (compatible with your LangChain version)
git_commit_tool = StructuredTool.from_function(
    func=git_commit,
    name="git_commit",
    description="Create a git commit with the given message. Stages all changes and commits them using conventional commit style."
)

git_branch_tool = StructuredTool.from_function(
    func=git_branch,
    name="git_branch",
    description="Create and switch to a new git branch with the given name."
)

ALL_TOOLS = [write_file, read_file, git_commit_tool, git_branch_tool]


# ─────────────────────────────────────────────────────────────────────────────
# AGENT CHAINS
# ─────────────────────────────────────────────────────────────────────────────
from src.agents.planner import create_planner_chain
from src.agents.coder   import create_coder_chain
from src.agents.tester  import create_tester_chain

planner_chain = create_planner_chain(manager.get_llm())
coder_chain   = create_coder_chain(manager.get_llm(), ALL_TOOLS)
tester_chain  = create_tester_chain(manager.get_llm())


# ─────────────────────────────────────────────────────────────────────────────
# STATE & GRAPH
# ─────────────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    task_id: str
    query: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_role: Literal["planner", "coder", "tester", "tools"]
    manifest: dict | None
    iteration: int
    status: str


def planner_node(state: AgentState):
    print(f"[{state['task_id']}] Planner (iter {state['iteration']})")
    response = manager.invoke_safe(planner_chain, {"messages": state["messages"]})
    return {"messages": [response], "current_role": "planner", "iteration": state["iteration"] + 1}


def coder_node(state: AgentState):
    print(f"[{state['task_id']}] Coder (iter {state['iteration']})")
    response: AIMessage = manager.invoke_safe(coder_chain, {"messages": state["messages"]})

    content = response.content.strip() if hasattr(response, "content") else ""
    tool_count = len(getattr(response, "tool_calls", []))

    print(f"   → Coder output: {len(content)} chars | tool_calls: {tool_count}")

    if len(content) < 15 and tool_count == 0:
        print("   ⚠️ Coder returned almost nothing → forcing handoff")
        response = AIMessage(content="Handoff to planner: Coder produced empty output. Please use a stronger model or simplify task.")

    return {"messages": [response], "current_role": "coder", "iteration": state["iteration"] + 1}


def tester_node(state: AgentState):
    print(f"[{state['task_id']}] Tester (iter {state['iteration']})")
    input_dict = {"messages": state["messages"]}
    if state.get("manifest"):
        input_dict["success_criteria"] = state["manifest"].get("success_criteria", "")
    response = manager.invoke_safe(tester_chain, input_dict)
    return {"messages": [response], "current_role": "tester", "iteration": state["iteration"] + 1}


tool_node = ToolNode(tools=ALL_TOOLS)


def route_next(state: AgentState) -> str:
    last = state["messages"][-1]
    content = getattr(last, "content", "").lower()

    if getattr(last, "tool_calls", None):
        return "tools"
    if "success" in content and len(content) < 400:
        return "end"
    if "handoff to coder" in content or "implement" in content:
        return "coder"
    if "handoff to tester" in content or "evaluate" in content or "test" in content:
        return "tester"
    return "planner"


workflow = StateGraph(state_schema=AgentState)
workflow.add_node("planner", planner_node)
workflow.add_node("coder",   coder_node)
workflow.add_node("tester",  tester_node)
workflow.add_node("tools",   tool_node)

workflow.set_entry_point("planner")
workflow.add_conditional_edges("planner", route_next, {"coder": "coder", "tester": "tester", "planner": "planner", "end": END})
workflow.add_conditional_edges("coder",   route_next, {"tools": "tools", "tester": "tester", "planner": "planner", "end": END})
workflow.add_conditional_edges("tester",  route_next, {"planner": "planner", "end": END})
workflow.add_edge("tools", "coder")

graph = workflow.compile()


class PARuntime:
    def __init__(self):
        self.graph = graph

    def add_task(self, user_query: str, focus_manifest: dict | None = None):
        task_id = str(uuid.uuid4())
        initial_state = AgentState(
            task_id=task_id,
            query=user_query,
            messages=[HumanMessage(content=user_query)],
            current_role="planner",
            manifest=focus_manifest,
            iteration=0,
            status="NotStarted"
        )

        print(f"Starting task {task_id}: {user_query[:80]}...")
        final_state = self.graph.invoke(initial_state)

        final_msg = final_state["messages"][-1].content
        status = "Succeeded" if "SUCCESS" in final_msg.upper() else "Completed/Failed"
        print(f"Task {task_id} finished → {status}")
        print("Last message:", final_msg[:600], "...")
        return final_state


if __name__ == "__main__":
    runtime = PARuntime()
    manifest = None
    try:
        with open("example_focus.yaml") as f:
            manifest = yaml.safe_load(f)
        print(f"Loaded Focus: {manifest.get('title')}")
    except FileNotFoundError:
        print("No example_focus.yaml → running without manifest")

    runtime.add_task(
        user_query="Create hello_foci.py that prints 'Foci v0.1 is alive!' and the current Python version (import sys; print(sys.version))",
        focus_manifest=manifest
    )