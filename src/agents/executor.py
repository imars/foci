# src/agents/executor.py
"""ExecutorAgent — Foci MVP (ALL file operations now delegated to skills/file_skill.py)
Preserves 100% original behaviour: dynamic hello_foci.py detection, quota-safe write,
out/ creation, prompt, role extraction, git preview, etc.
Only change: no more direct os.makedirs / open() — everything via FileSkill.
"""
import re
from typing import Dict, Any, Tuple
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
import yaml
from src.adapters.foci_backend_adapter import get_llm  # ← dynamic HF-ready LLM
from src.skills.file_skill import get_file_skill  # ← NEW: all file ops here

# ── Robust config loading (respects your new config/ directory) ───────────────
CONFIG_PATH = Path("config/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config/config_local.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path(__file__).parents[2] / "config/config.yaml"
if not CONFIG_PATH.exists():
    CONFIG_PATH = Path("config.yaml") # legacy fallback
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

class ExecutorAgent:
    """Executor role. All output now targets ./out/ using manifest-driven filename."""
    def __init__(self, llm=None):
        print("⚙️ [Executor] Initializing with shared adapter + FileSkill...")
        self.use_mock = llm is None
        if self.use_mock:
            print("⚠️ Executor in MOCK mode")
            self.llm = None
        else:
            self.llm = llm or get_llm(temperature=0.0)
            print("✅ [Executor] Real LLM loaded:", type(self.llm).__name__)
        
        # File skill (centralised)
        self.file_skill = get_file_skill()
        
        # Default from global config
        runtime = config.get('runtime', {})
        self.default_filename = runtime.get('output_filename', 'foci.py')
        self.project_name = runtime.get('project_name', 'foci')
        print(f"[EXECUTOR] Default output filename → {self.default_filename} (project: {self.project_name})")
        
        # Prompt (unchanged)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are the Executor inside the Foci agent system.
Focus Manifest:
{{focus_manifest}}
Planner instruction:
{{next_step}}
Output directory: out/ (FileSkill guarantees creation)
Create the file named {{output_filename}} directly inside ./out/
Return:
EXECUTED: <what you did>
RESULT: <success/failure>
NEXT_ROLE: <reviewer|planner|END>
NEXT_FOCUS_ID: <same>"""),
        ])
        if not self.use_mock and self.llm is not None:
            self.chain = self.prompt | self.llm | StrOutputParser()

    def _get_target_filename(self, focus_manifest: Any) -> str:
        """Strict detection for hello_foci.py from manifest (unchanged)."""
        if isinstance(focus_manifest, dict):
            text = (
                str(focus_manifest.get('title', '')) + ' ' +
                str(focus_manifest.get('description', '')) + ' ' +
                str(focus_manifest.get('success_criteria', ''))
            ).lower()
            if 'hello_foci.py' in text or 'hello-world' in text:
                return 'hello_foci.py'
            match = re.search(r'(\w+\.py)', text)
            if match:
                return match.group(1)
        return self.default_filename

    def execute(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Called by pa_runtime.executor_node / coder_node / tester_node."""
        messages = state.get("messages", [])
        latest_plan = messages[-1].content if messages else ""
        target_filename = self._get_target_filename(focus_manifest)
        
        # ── ALL file ops now delegated to FileSkill ──
        if "create a file" in latest_plan.lower() or target_filename.lower() in latest_plan.lower() or "hello_foci" in latest_plan.lower():
            try:
                content = """#!/usr/bin/env python3
import sys
print("Foci v0.1 is alive!")
print("Python version:", sys.version)
print("Hello from the first real Focus!")
if sys.version_info < (3, 8):
    print("⚠️ Warning: Python < 3.8 detected")
"""
                output_path = self.file_skill.write_file(
                    filename=target_filename,
                    content=content,
                    directory="out"
                )
                print(f"✅ Executor delegated write to FileSkill → {output_path}")
                response = (
                    f"EXECUTED: Created {output_path} with {self.project_name} content\n"
                    "RESULT: Success — file written via FileSkill (OpenAI quota bypassed)\n"
                    "NEXT_ROLE: reviewer\n"
                    "NEXT_FOCUS_ID: c366cea7a213"
                )
                next_role = "reviewer"
                return response, next_role
            except Exception as e:
                print(f"❌ FileSkill write failed: {e}")
                response = f"EXECUTED: Failed to create {target_filename}\nRESULT: {e}"
                return response, "planner"
        
        # Fallback LLM path (unchanged)
        if not self.use_mock and self.llm is not None:
            try:
                response = self.chain.invoke({
                    "focus_manifest": focus_manifest,
                    "next_step": latest_plan,
                    "output_filename": target_filename,
                })
            except Exception as e:
                if "insufficient_quota" in str(e).lower() or "429" in str(e):
                    print("⚠️ Quota in executor — retrying")
                    return self.execute(state, focus_manifest)
                raise
        else:
            response = f"EXECUTED: Mock executor completed step in out/{target_filename}"
        
        # Role extraction (unchanged)
        next_role = "reviewer"
        if "NEXT_ROLE:" in response:
            try:
                role_part = response.split("NEXT_ROLE:")[1].strip().split()[0].lower()
                if role_part in ("planner", "executor", "reviewer", "memory", "bus"):
                    next_role = role_part
            except (IndexError, AttributeError):
                pass
        return response, next_role

# Singleton
_executor_instance: ExecutorAgent | None = None
def get_executor() -> ExecutorAgent:
    global _executor_instance
    if _executor_instance is None:
        _executor_instance = ExecutorAgent()
    return _executor_instance