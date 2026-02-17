# src/runtime/pa_runtime.py
import uuid
import yaml
import json
import time
from pathlib import Path
from typing import Annotated, TypedDict, Sequence, Literal, Dict, Any, List, Optional

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.tools import tool
#from langchain_core.exceptions import RateLimitError
from openai import RateLimitError as OpenAIRateLimitError
from langchain_core.language_models import BaseLanguageModel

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
# CONFIG LOADING
# ─────────────────────────────────────────────────────────────────────────────

CONFIG_PATH = Path(__file__).parent.parent.parent / "config.yaml"

try:
    with CONFIG_PATH.open("r") as f:
        CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    print(f"Warning: {CONFIG_PATH} not found → using defaults")
    CONFIG = {
        "inference": {
            "engine": "ollama",
            "model": "qwen3:4b",
            "temperature": 0.35,
            "base_url": "http://localhost:11434",
            "api_key": "fake-key"
        }
    }

INF = CONFIG.get("inference", {})


# ─────────────────────────────────────────────────────────────────────────────
# LLM MANAGER – dynamic priority from YAML + usage tracking & switching
# ─────────────────────────────────────────────────────────────────────────────

class LLMManager:
    def __init__(self):
        # Try to load priority list from YAML (preferred location first)
        priority_path = Path(__file__).parent.parent.parent / "config" / "model_priority.yaml"
        fallback_path = Path(__file__).parent.parent.parent / "model_priority.yaml"

        loaded = False
        for path in [priority_path, fallback_path]:
            if path.is_file():
                try:
                    with path.open("r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                    self.providers: List[Dict[str, Any]] = data.get("providers", [])
                    if self.providers:
                        loaded = True
                        print(f"Loaded model priority from {path}")
                        break
                except Exception as e:
                    print(f"Error loading {path}: {e}")

        if not loaded or not self.providers:
            print("No valid model_priority.yaml found → using safe defaults")
            self.providers = [
                {"engine": "ollama", "model": "qwen3:4b", "base_url": "http://localhost:11434", "limits": {"infinite": True}},
                {"engine": "openrouter", "model": "stepfun/step-3.5-flash:free", "base_url": "https://openrouter.ai/api/v1", "api_key": INF.get("api_key"), "limits": {"rpm": 30, "rpd": 200}},
                {"engine": "openrouter", "model": "z-ai/glm-4.5-air:free", "base_url": "https://openrouter.ai/api/v1", "api_key": INF.get("api_key"), "limits": {"rpm": 30, "rpd": 200}},
                {"engine": "openrouter", "model": "openrouter/free", "base_url": "https://openrouter.ai/api/v1", "api_key": INF.get("api_key"), "limits": {"rpm": 20, "rpd": 100}},
            ]

        self.current_idx = 0
        self.llms: Dict[str, BaseLanguageModel] = {}
        self.usage: Dict[str, Dict[str, Any]] = {}
        self.memory = SimpleMemory(path='data/llm_usage.json')
        self._load_usage()

        print("Active model priority order:")
        for i, p in enumerate(self.providers):
            print(f"  {i+1}. {p['engine']}:{p['model']}  (limits: {p.get('limits', {})})")

    def _provider_key(self, provider: Dict[str, Any]) -> str:
        return f"{provider['engine']}:{provider['model']}:{provider.get('base_url','')}"

    def _load_usage(self):
        saved = self.memory.retrieve('llm_usage')
        if isinstance(saved, dict):
            self.usage = saved

    def _save_usage(self):
        self.memory.store('llm_usage', self.usage)

    def _create_llm(self, provider: Dict[str, Any]) -> BaseLanguageModel:
        key = self._provider_key(provider)
        if key in self.llms:
            return self.llms[key]

        engine = provider['engine'].lower()
        model = provider['model']
        temp = INF.get("temperature", 0.35)
        base_url = provider.get("base_url")
        api_key = provider.get("api_key")

        if engine == "ollama":
            if not ChatOllama:
                raise ImportError("langchain-ollama not installed")
            llm = ChatOllama(model=model, temperature=temp, base_url=base_url or "http://localhost:11434")
        elif engine in ("openrouter", "openai", "openai-compatible"):
            if not ChatOpenAI:
                raise ImportError("langchain-openai not installed")
            if not api_key or api_key in ("fake-key", ""):
                raise ValueError(f"Valid api_key required for {engine}")
            llm = ChatOpenAI(
                model=model,
                temperature=temp,
                base_url=base_url,
                api_key=api_key,
                max_retries=3,
                timeout=90.0
            )
        else:
            raise ValueError(f"Unsupported engine: {engine}")

        self.llms[key] = llm
        return llm

    def get_llm(self) -> BaseLanguageModel:
        attempts = 0
        while attempts < len(self.providers):
            provider = self.providers[self.current_idx]
            key = self._provider_key(provider)

            if key not in self.usage:
                self.usage[key] = {'requests': 0, 'tokens': 0, 'last_reset': time.time()}

            limits = provider.get("limits", {})
            if limits.get("infinite"):
                return self._create_llm(provider)

            # Near-limit check (80% threshold)
            if ('rpd' in limits and self.usage[key]['requests'] >= limits['rpd'] * 0.85) or \
               ('tpd' in limits and self.usage[key]['tokens'] >= limits.get('tpd', float('inf')) * 0.85):
                print(f"[{key}] near limit → switching")
                self._switch()
                attempts += 1
                continue

            return self._create_llm(provider)

        raise RuntimeError("All configured providers exhausted or rate-limited")

    def _switch(self):
        self.current_idx = (self.current_idx + 1) % len(self.providers)
        print(f"Switched to: {self.providers[self.current_idx]['model']}")

    def record_usage(self, provider: Dict[str, Any], tokens_used: int = 0):
        key = self._provider_key(provider)
        self.usage[key]['requests'] += 1
        self.usage[key]['tokens'] += tokens_used
        self._save_usage()

    def invoke_safe(self, chain, input_data, max_retries=3):
        backoff = 1
        for attempt in range(max_retries):
            try:
                response = chain.invoke(input_data)
                # Rough token estimate
                tokens = (len(str(input_data)) + len(response.content)) // 4
                self.record_usage(self.providers[self.current_idx], tokens)
                return response
            except OpenAIRateLimitError as e:                           # ← changed here
                print(f"Rate limit hit: {e} – waiting {backoff}s then switching")
                time.sleep(backoff)
                backoff *= 2
                self._switch()
            except (OpenAIRateLimitError, openai.APIError) as e:   # catches 429 + other API issues
                print(f"API error (possibly rate limit): {e} – switching after backoff")
                time.sleep(backoff)
                backoff *= 2
                self._switch()
            except Exception as e:
                print(f"LLM invocation error: {e}")
                self._switch()
        raise RuntimeError("Max retries exceeded – all providers failed")


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL MANAGER INSTANCE
# ─────────────────────────────────────────────────────────────────────────────

manager = LLMManager()


# ─────────────────────────────────────────────────────────────────────────────
# SKILLS / TOOLS
# ─────────────────────────────────────────────────────────────────────────────

from src.skills.git_skill import git_commit, git_branch

@tool
def write_file(path: str, content: str) -> str:
    """Write content to the given file path (overwrites if exists)."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Success: Wrote {len(content)} characters to {path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


@tool
def read_file(path: str) -> str:
    """Read and return the entire content of a file."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {str(e)}"


git_commit_tool = tool(git_commit)
git_branch_tool = tool(git_branch)

ALL_TOOLS = [write_file, read_file, git_commit_tool, git_branch_tool]


# ─────────────────────────────────────────────────────────────────────────────
# AGENT CHAINS
# ─────────────────────────────────────────────────────────────────────────────

from src.agents.planner import create_planner_chain
from src.agents.coder import create_coder_chain
from src.agents.tester import create_tester_chain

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
    response: AIMessage = manager.invoke_safe(planner_chain, {"messages": state["messages"]})
    return {
        "messages": [response],
        "current_role": "planner",
        "iteration": state["iteration"] + 1
    }


def coder_node(state: AgentState):
    print(f"[{state['task_id']}] Coder (iter {state['iteration']})")
    response: AIMessage = manager.invoke_safe(coder_chain, {"messages": state["messages"]})
    return {
        "messages": [response],
        "current_role": "coder",
        "iteration": state["iteration"] + 1
    }


def tester_node(state: AgentState):
    print(f"[{state['task_id']}] Tester (iter {state['iteration']})")
    input_dict = {"messages": state["messages"]}
    if state.get("manifest"):
        input_dict["success_criteria"] = state["manifest"].get("success_criteria", "")
    response: AIMessage = manager.invoke_safe(tester_chain, input_dict)
    return {
        "messages": [response],
        "current_role": "tester",
        "iteration": state["iteration"] + 1
    }


tool_node = ToolNode(tools=ALL_TOOLS)


def route_next(state: AgentState) -> str:
    last_msg = state["messages"][-1]

    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"

    if state["iteration"] >= 15:
        return "end"

    content = getattr(last_msg, "content", "").lower()

    if "success" in content and len(content) < 400:
        return "end"

    if any(x in content for x in ["handoff to coder", "implement", "write", "create file"]):
        return "coder"
    if any(x in content for x in ["handoff to tester", "evaluate", "test", "validate"]):
        return "tester"

    return "planner"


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

workflow.add_edge("tools", "coder")  # return to caller after tool execution

graph = workflow.compile()


# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME CLASS
# ─────────────────────────────────────────────────────────────────────────────

class PARuntime:
    def __init__(self):
        self.graph = graph
        # self.bus = LocalBus()           # TODO: re-enable when needed
        # self.memory = SimpleMemory()    # separate from LLM usage memory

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
        final_status = "Succeeded" if "SUCCESS" in final_msg.upper() else "Completed/Failed"

        print(f"Task {task_id} finished → {final_status}")
        print("Last message:", final_msg[:500], "...")

        return final_state


# ─────────────────────────────────────────────────────────────────────────────
# Entry point (smoke test)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    runtime = PARuntime()

    manifest = None
    try:
        with open("example_focus.yaml", "r") as f:
            manifest = yaml.safe_load(f)
        print(f"Loaded Focus: {manifest.get('title', 'Untitled')}")
    except FileNotFoundError:
        print("No example_focus.yaml found → running without manifest")

    runtime.add_task(
        user_query=(
            "Create hello_foci.py that prints 'Foci v0.1 is alive!' "
            "and the current Python version (import sys; print(sys.version))"
        ),
        focus_manifest=manifest
    )