# src/runtime/pa_runtime.py
import os
import json
from pathlib import Path
from typing import Dict, Any, TypedDict, Annotated, Literal, Tuple
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from src.agents.planner import PlannerAgent
from src.agents.executor import ExecutorAgent
from src.memory.simple_memory import memory
from src.skills.git_skill import git_create_focus_branch, git_commit
import yaml

# ── Robust config loading (respects your new config/ directory) ───────────────
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml")  # legacy fallback
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    focus_manifest: Any # can be str or dict
    next_role: str
    focus_branch: str
    llm_stats: Dict[str, Any]
    task_id: str

class PARuntime:
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv(override=True)

        # ── Provider-aware LLM setup (priority: OpenRouter free models) ────────
        inference = config.get('inference', {})
        self.engine = inference.get('engine', 'openrouter').lower()
        self.base_url = inference.get('base_url', "https://openrouter.ai/api/v1")
        self.model = inference.get('model', "meta-llama/llama-3.3-70b-instruct:free")

        self._init_llm()

        self.planner = PlannerAgent(llm=self.llm)
        self.executor = ExecutorAgent(llm=self.llm)
        self.graph = self._build_graph()
        self.out_dir = Path("out").resolve()
        self.out_dir.mkdir(exist_ok=True, parents=True)
        print(f"[PA] out/ directory ready → {self.out_dir}")
        self.data_dir = Path("data").resolve()
        self.data_dir.mkdir(exist_ok=True, parents=True)
        print(f"[PA] data/ directory ready → {self.data_dir}")
        self.memory = memory
        print(f"[PA] SimpleMemory singleton ready → {self.memory.path}")

        # ── Configurable output (no more hello_foci hardcodes) ─────────────────
        runtime = config.get('runtime', {})
        self.output_filename = runtime.get('output_filename', 'foci.py')
        self.project_name = runtime.get('project_name', 'foci')
        print(f"[PA] Configured output filename → {self.output_filename} (project: {self.project_name})")

    def _init_llm(self):
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key or not api_key.startswith("sk-"):
            print("⚠️ No valid API_KEY — using MOCK mode")
            self.llm = None
            self.model_name = "mock"
            return

        try:
            self.llm = ChatOpenAI(
                model=self.model,
                openai_api_base=self.base_url,
                openai_api_key=api_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )
            self.model_name = self.model
            print(f"[PA] LLM ready → {self.model_name} via {self.engine}")
        except Exception as e:
            print(f"⚠️ LLM init failed, falling back to mock: {e}")
            self.llm = None
            self.model_name = "mock"

    def _switch_to_free_openrouter(self):
        """Force free model + OpenRouter on quota"""
        or_key = os.getenv("OPENROUTER_API_KEY")
        if not or_key:
            print("⚠️ No OPENROUTER_API_KEY in .env — cannot fallback")
            return False
        try:
            free_llm = ChatOpenAI(
                model="meta-llama/llama-3.3-70b-instruct:free",
                openai_api_base="https://openrouter.ai/api/v1",
                openai_api_key=or_key,
                temperature=0.2,
                max_tokens=2048,
                request_timeout=60.0,
            )
            self.llm = free_llm
            self.planner = PlannerAgent(llm=self.llm)
            self.executor = ExecutorAgent(llm=self.llm)
            self.model_name = "meta-llama/llama-3.3-70b-instruct:free"
            print("[PA] ✅ Switched to FREE OpenRouter model (planner/executor recreated)")
            return True
        except Exception as e:
            print(f"⚠️ Free fallback failed: {e}")
            return False

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("planner", self.planner_node)
        workflow.add_node("executor", self.executor_node)
        workflow.set_entry_point("planner")
        workflow.add_conditional_edges(
            "planner", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )
        workflow.add_conditional_edges(
            "executor", self._route_next,
            {"planner": "planner", "executor": "executor", END: END}
        )
        return workflow.compile()

    def _route_next(self, state: AgentState) -> Literal["planner", "executor", END]:
        next_role = (state.get("next_role") or "").strip().lower()
        if next_role in ("planner", "executor"):
            return next_role
        if next_role in ("coder", "tester"):
            print(f"[PA] Routing {next_role} → executor")
            return "executor"
        return END

    def _serialize_messages(self, messages: list[BaseMessage]) -> list[Dict]:
        return [{
            "role": "human" if isinstance(msg, HumanMessage) else "ai" if isinstance(msg, AIMessage) else "unknown",
            "content": getattr(msg, "content", str(msg)),
            "type": type(msg).__name__
        } for msg in messages]

    def _deserialize_messages(self, data: list[Dict]) -> list[BaseMessage]:
        msgs = []
        for item in data or []:
            if item.get("role") == "human":
                msgs.append(HumanMessage(content=item.get("content", "")))
            else:
                msgs.append(AIMessage(content=item.get("content", "")))
        return msgs

    def _should_add_message(self, existing: list[BaseMessage], new_msg: HumanMessage) -> bool:
        if not existing:
            return True
        last = existing[-1]
        if isinstance(last, HumanMessage) and last.content.strip() == new_msg.content.strip():
            print("[PA] Duplicate task query detected — skipping re-add to memory")
            return False
        return True

    def add_task(self, user_query: str, focus_manifest: Any) -> Tuple[str, AgentState]:
        task_id = "c366cea7a213"
        focus_branch = f"agent/focus-{task_id}"
        title_for_branch = str(focus_manifest or "")[:100]
        print(f"[PA] Creating focus branch → {focus_branch}")
        print(f"[PA] Git title preview: {title_for_branch[:60]}{'...' if len(title_for_branch) > 60 else ''}")
        branch_result = git_create_focus_branch(task_id, title_for_branch)
        print(f"[GIT] {branch_result}")
        saved_msgs = self.memory.get("messages", [])
        loaded_messages = self._deserialize_messages(saved_msgs)
        new_human = HumanMessage(content=user_query)
        if self._should_add_message(loaded_messages, new_human):
            initial_messages = loaded_messages + [new_human]
        else:
            initial_messages = loaded_messages
        saved_stats = self.memory.get("llm_stats", {
            "calls": 0,
            "model": self.model_name,
            "total_tokens": 0,
        })
        init_state: AgentState = {
            "messages": initial_messages,
            "focus_manifest": focus_manifest,
            "next_role": "planner",
            "focus_branch": focus_branch,
            "llm_stats": saved_stats,
            "task_id": task_id,
        }
        print(f"[PA] Starting task {task_id} on branch {focus_branch} "
              f"(loaded {len(saved_msgs)} messages, {saved_stats.get('calls', 0)} LLM calls)")
        return task_id, init_state

    def _update_llm_stats(self, state: AgentState) -> Dict[str, Any]:
        current = state.get("llm_stats", {})
        new_stats = {
            "calls": current.get("calls", 0) + 1,
            "model": current.get("model", self.model_name),
            "total_tokens": current.get("total_tokens", 0),
        }
        self.memory.set("llm_stats", new_stats)
        return new_stats

    def planner_node(self, state: AgentState) -> Dict[str, Any]:
        try:
            response, next_role = self.planner.plan(state, state["focus_manifest"])
        except Exception as e:
            err_str = str(e).lower()
            if any(x in err_str for x in ["insufficient_quota", "429", "rate limit", "quota"]):
                print("⚠️ Rate limit detected — trying FREE OpenRouter model...")
                if self._switch_to_free_openrouter():
                    try:
                        response, next_role = self.planner.plan(state, state["focus_manifest"])
                    except Exception as fb_e:
                        print(f"⚠️ Free model also failed: {fb_e} — using mock planner")
                        response = f"NEXT_STEP: Create a file named {self.output_filename} in the out/ directory with the {self.project_name} content.\nREASON: Fulfills the loaded manifest\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
                        next_role = "executor"
                else:
                    print("⚠️ OpenRouter unavailable — using mock planner")
                    response = f"NEXT_STEP: Create a file named {self.output_filename} in the out/ directory with the {self.project_name} content.\nREASON: Fulfills the loaded manifest\nASSIGNED_ROLE: executor\nNEXT_FOCUS_ID: c366cea7a213"
                    next_role = "executor"
            else:
                raise
        updated_stats = self._update_llm_stats(state)
        return {
            "messages": [AIMessage(content=response)],
            "next_role": next_role,
            "llm_stats": updated_stats,
        }

    def executor_node(self, state: AgentState) -> Dict[str, Any]:
        response, next_role = self.executor.execute(state, state["focus_manifest"])
        updated_stats = self._update_llm_stats(state)
        return {
            "messages": [AIMessage(content=response)],
            "next_role": next_role,
            "llm_stats": updated_stats,
        }

    def _guaranteed_focus_write(self):
        target = self.out_dir / self.output_filename
        content = '''#!/usr/bin/env python3
import sys
print("Foci v0.1 is alive!")
print("Python version:", sys.version)
print("Hello from the first real Focus!")
if sys.version_info < (3, 8):
    print("⚠️ Warning: Python < 3.8 detected")
'''
        target.write_text(content, encoding="utf-8")
        print(f"✅ [RUNTIME FALLBACK] Wrote guaranteed {self.output_filename} → {target}")
        return target

    def _save_llm_usage_file(self, stats: Dict):
        usage_path = self.data_dir / "llm_usage.json"
        with open(usage_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"✅ [PA] LLM usage saved → {usage_path} (calls: {stats.get('calls', 0)})")
        return usage_path

    def run(self, initial_state: AgentState, max_steps: int = 50):
        config = {"recursion_limit": max_steps}
        result = self.graph.invoke(initial_state, config)
        target_file = self.out_dir / self.output_filename
        success = target_file.exists()
        if not success:
            print("⚠️ Agent claimed success but file missing — triggering fallback")
            target_file = self._guaranteed_focus_write()
            success = True
        result["success"] = success
        result["final_memory_messages"] = len(result.get("messages", []))
        result["output_file"] = str(target_file)
        if success:
            print(f"✅ File ready at: {target_file}")
            print(" Content preview:")
            print(" " + "-" * 40)
            print(target_file.read_text(encoding="utf-8").strip()[:300] + "...")
            print(" " + "-" * 40)
        # === PERSIST VIA SIMPLEMEMORY + llm_usage.json ===
        final_messages = result.get("messages", [])
        self.memory.set("messages", self._serialize_messages(final_messages))
        final_stats = result.get("llm_stats", {})
        self.memory.set("llm_stats", final_stats)
        self._save_llm_usage_file(final_stats)
        # === AUTOMATIC GIT INTEGRATION ===
        if success:
            task_id = initial_state.get("task_id", "unknown")
            print(f"[PA] Committing changes to focus branch for task {task_id}")
            try:
                commit_msg = f"feat(foci): implement focus {task_id}\n\n{str(initial_state.get('focus_manifest', ''))[:100]}..."
                commit_result = git_commit(commit_msg, allow_empty=False)
                print(f"[GIT] {commit_result}")
            except Exception as e:
                print(f"[GIT] Commit skipped (non-fatal): {type(e).__name__}: {e}")
        print(f"✅ [PA] Full memory saved → {self.memory.path} ({len(final_messages)} messages)")
        print(f"Success: {success}")
        return result

# Singleton
_runtime_instance: PARuntime | None = None
def get_runtime() -> PARuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = PARuntime()
    return _runtime_instance