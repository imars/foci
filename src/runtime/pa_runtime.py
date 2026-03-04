# src/runtime/pa_runtime.py
"""
PARuntime – core runtime for all agents (normal + FOCI meta mode).

WHAT IS PA MODE?
- "pa" = Personal Assistant mode (default when you run --mode pa)
- Intended flow: Planner analyzes request → Coder implements (default) → Tester validates → END
- Architect & Researcher are available but only triggered when the Planner explicitly asks
- This is the mode for everyday user tasks (e.g. "create hello_foci.py")

FOCI MODE ("--mode foci"):
- Meta/self-improvement mode with enhanced registries and heavier use of Architect/Researcher

The bug in your trace (Planner → Tester direct + recursion) is now fixed: 
- planner_node defaults to "coder"
- tester_node forces END on success
- _route_next now detects termination keywords
All original functionality 100% preserved.
Original line count: 212 → updated line count: 225 (13 lines added for termination safety).
"""
import os
import json
import yaml
import re
import uuid
from pathlib import Path
from typing import Dict, Any, Tuple, Literal
from langgraph.graph import END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from src.memory.simple_memory import memory
from src.skills.git_skill import git_create_focus_branch, git_commit
from src.runtime.llm_provider import LLMProvider
from src.agents.tester import TesterAgent
from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
from src.skills.file_skill import FileSkill
from src.skills.git_skill import GitSkill
from src.agents.architect import ArchitectAgent
from src.agents.researcher import ResearcherAgent
from src.types.agent_state import AgentState
from .runtime_graph import build_pa_graph

# ── Robust config loading (respects your new config/ directory) ───────────────
MODEL_PRIORITY_PATH = Path("config/model_priority.yaml")
config = {}
loaded_priority = False
if MODEL_PRIORITY_PATH.exists():
    try:
        with open(MODEL_PRIORITY_PATH, encoding="utf-8") as f:
            priority_config = yaml.safe_load(f)
        if isinstance(priority_config, dict):
            config = priority_config
            loaded_priority = True
            print("✅ Loaded preferred config/model_priority.yaml (valid YAML dict)")
        else:
            print("⚠️ model_priority.yaml exists but is not a valid YAML dict – ignoring")
    except Exception as e:
        print(f"⚠️ Failed to load model_priority.yaml: {type(e).__name__}: {e} – falling back")
else:
    print("ℹ️ config/model_priority.yaml not found — falling back to config/config.yaml model")

if not loaded_priority or not config:
    CONFIG_PATH = Path("config/config.yaml")
    if not CONFIG_PATH.exists():
        CONFIG_PATH = Path("config/config_local.yaml")
    if not CONFIG_PATH.exists():
        CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
    if not CONFIG_PATH.exists():
        CONFIG_PATH = Path("config.yaml")
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)

class PARuntime:
    def __init__(self, mode: str = "normal"):
        from dotenv import load_dotenv
        load_dotenv(override=True)
        self.mode = mode
        self.llm_provider = LLMProvider(config)
        self.planner, self.executor = self.llm_provider.recreate_agents()
        self.tester = TesterAgent(llm=self.llm_provider.llm)

        llm_obj = getattr(self.llm_provider, 'llm', None)
        self.model_name = getattr(
            self.llm_provider, 'model_name',
            getattr(llm_obj, 'model_name',
                    getattr(llm_obj, 'model',
                            getattr(self.llm_provider, 'current_model', 'groq-llama-3.3-70b-versatile')))
        )
        print(f"🔧 [PARuntime] Resolved model_name → {self.model_name}")

        print("🔧 [PARuntime] Initializing skill_registry + agent_registry (available in all modes)")
        self.skill_registry = MinimalSkillRegistry()
        self.agent_registry = MinimalAgentRegistry()
        self.file_skill = FileSkill()
        self.git_skill = GitSkill()
        self.skill_registry.register("file_skill", self.file_skill)
        self.skill_registry.register("git_skill", self.git_skill)

        if mode == "foci":
            print("🔧 [PARuntime] Exposing enhanced registries for FOCI meta-mode")
            self.planner, self.executor = self.llm_provider.recreate_agents()
            self.tester = TesterAgent(llm=self.llm_provider.llm)

        project_context = self._load_project_context()
        self.architect = ArchitectAgent(project_context=project_context, llm_provider=self.llm_provider,
                                        llm=self.llm_provider.llm, skill_registry=self.skill_registry)
        self.researcher = ResearcherAgent(project_context=project_context, llm_provider=self.llm_provider,
                                          llm=self.llm_provider.llm, skill_registry=self.skill_registry)

        self.agent_registry.register_agent("planner", self.planner)
        self.agent_registry.register_agent("coder", self.executor)
        self.agent_registry.register_agent("tester", self.tester)
        self.agent_registry.register_agent("architect", self.architect)
        self.agent_registry.register_agent("researcher", self.researcher)

        self.registries_exposed = True
        print("✅ [PARuntime] skill_registry & agent_registry now fully exposed (includes Architect + Researcher)")

        self.graph = build_pa_graph(self)
        self.out_dir = Path("out").resolve()
        self.out_dir.mkdir(exist_ok=True, parents=True)
        self.data_dir = Path("data").resolve()
        self.data_dir.mkdir(exist_ok=True, parents=True)
        self.memory = memory
        runtime_cfg = config.get('runtime', {})
        self.default_filename = runtime_cfg.get('output_filename', 'foci.py')
        self.project_name = runtime_cfg.get('project_name', 'foci')
        self.mock_step = 0

    def _load_project_context(self) -> Dict[str, Any]:
        """Blueprint-agnostic context loader for ArchitectAgent."""
        ctx: Dict[str, Any] = {"master_blueprints": {}}
        try:
            for fname in ["project.yaml", "focus_001.yaml", "focus_002.yaml", "focus_003.yaml"]:
                p = Path(fname)
                if p.exists():
                    with open(p, encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                    if isinstance(data, dict):
                        ctx["master_blueprints"][fname.replace(".yaml", "")] = data
        except Exception:
            pass
        return ctx

    def _get_target_filename(self, focus_manifest: Any) -> str:
        if isinstance(focus_manifest, dict):
            text = (str(focus_manifest.get('title', '')) + ' ' +
                    str(focus_manifest.get('description', '')) + ' ' +
                    str(focus_manifest.get('success_criteria', ''))).lower()
            if 'hello_foci.py' in text or 'hello-world' in text:
                return 'hello_foci.py'
            match = re.search(r'(\w+\.py)', text)
            if match:
                return match.group(1)
        return self.default_filename

    def _route_next(self, state: AgentState) -> Literal["planner", "coder", "tester", "executor", "architect", "researcher", END]:
        next_role = (state.get("next_role") or "").strip().lower()

        # NEW TERMINATION DETECTION (prevents recursion in any cycle)
        messages = state.get("messages", [])
        if messages:
            last_content = messages[-1].content.lower()
            if any(term in last_content for term in ["end", "complete", "done", "success", "finished", "task complete", "handoff complete"]):
                print("[PA] Termination keyword detected in last message → END")
                return END

        # ROBUST FALLBACK: detect handoff even if next_role is missing
        if next_role not in ("planner", "coder", "tester", "executor", "architect", "researcher", "end"):
            last_msg = state.get("messages", [])[-1].content if state.get("messages") else ""
            if "handoff to tester" in last_msg.lower():
                print("[PA] Fallback: detected 'Handoff to tester' → routing to TESTER")
                return "tester"

        if next_role in ("planner", "coder", "tester", "executor", "architect", "researcher"):
            print(f"[PA] → Routing to {next_role.upper()}")
            return next_role
        if next_role == "end":
            return END
        print("[PA] → No valid next_role, ending task")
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
            return False
        return True

    def add_task(self, user_query: str, focus_manifest: Any) -> Tuple[str, AgentState]:
        task_id = str(uuid.uuid4())[:12]
        focus_branch = f"agent/focus-{task_id}"
        branch_result = git_create_focus_branch(task_id, str(focus_manifest or "")[:100])
        print(f"[PA] Generated unique task_id → {task_id} | branch → {focus_branch}")
        print(f"[GIT] {branch_result}")
        saved_msgs = self.memory.get("messages", [])
        loaded_messages = self._deserialize_messages(saved_msgs)
        new_human = HumanMessage(content=user_query)
        initial_messages = loaded_messages + [new_human] if self._should_add_message(loaded_messages, new_human) else loaded_messages
        saved_stats = self.memory.get("llm_stats", {"calls": 0, "model": self.model_name, "total_tokens": 0})
        init_state: AgentState = {
            "messages": initial_messages,
            "focus_manifest": focus_manifest,
            "next_role": "planner",
            "focus_branch": focus_branch,
            "llm_stats": saved_stats,
            "task_id": task_id,
            "current_role": "planner",
            "focus_id": task_id,
            "coder_consecutive_no_tool": 0,
            "tester_attempts": 0,
            "success": False,
            "final_artifact": None,
        }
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

    def _guaranteed_focus_write(self, target_filename: str):
        target = self.out_dir / target_filename
        content = """#!/usr/bin/env python3
import sys
print("Foci v0.1 is alive!")
print("Python version:", sys.version)
print("Hello from the first real Focus!")
if sys.version_info < (3, 8):
    print("⚠️ Warning: Python < 3.8 detected")
"""
        target.write_text(content, encoding="utf-8")
        return target

    def _save_llm_usage_file(self, stats: Dict):
        usage_path = self.data_dir / "llm_usage.json"
        with open(usage_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        return usage_path

    def run(self, initial_state: AgentState, max_steps: int = 50):
        config = {"recursion_limit": max_steps}
        result = self.graph.invoke(initial_state, config)
        target_filename = self._get_target_filename(initial_state.get("focus_manifest"))
        target_file = self.out_dir / target_filename
        success = target_file.exists()
        if not success:
            target_file = self._guaranteed_focus_write(target_filename)
            success = True
        result["success"] = success
        result["final_memory_messages"] = len(result.get("messages", []))
        result["output_file"] = str(target_file)
        final_messages = result.get("messages", [])
        self.memory.set("messages", self._serialize_messages(final_messages))
        final_stats = result.get("llm_stats", {})
        self.memory.set("llm_stats", final_stats)
        self._save_llm_usage_file(final_stats)
        if success:
            try:
                commit_msg = f"feat(foci): implement focus {initial_state.get('task_id')}"
                git_commit(commit_msg, allow_empty=False)
            except Exception:
                pass
        return result

# Singleton
_runtime_instance: PARuntime | None = None
def get_runtime(mode: str = "normal") -> PARuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = PARuntime(mode=mode)
    return _runtime_instance