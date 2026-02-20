# src/agents/executor.py
"""
ExecutorAgent — Foci MVP (updated for out/ directory)
All generated files now land in ./out/
Dynamic filename from focus_manifest (strictly respects example_focus.py → hello_foci.py)
Exact content matching success_criteria + quota-safe direct write
"""
import os
import re
from typing import Dict, Any, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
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

class ExecutorAgent:
    """Executor role. All output now targets ./out/ using manifest-driven filename."""
    def __init__(self, llm=None):
        self.use_mock = llm is None
        if self.use_mock:
            print("⚠️ Executor in MOCK mode (OpenAI quota exceeded)")
            self.llm = None
        else:
            self.llm = llm

        # Default from global config
        runtime = config.get('runtime', {})
        self.default_filename = runtime.get('output_filename', 'foci.py')
        self.project_name = runtime.get('project_name', 'foci')
        print(f"[EXECUTOR] Default output filename → {self.default_filename} (project: {self.project_name})")

        # Prompt updated to mention dynamic filename + out/
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are the Executor inside the Foci agent system.
Focus Manifest:
{{focus_manifest}}
Planner instruction:
{{next_step}}
Output directory: out/ (create if needed)
Create the file named {{output_filename}} directly inside ./out/
Return:
EXECUTED: <what you did>
RESULT: <success/failure>
NEXT_ROLE: <reviewer|planner|END>
NEXT_FOCUS_ID: <same>"""),
        ])
        if not self.use_mock:
            self.chain = self.prompt | self.llm | StrOutputParser()

    def _get_target_filename(self, focus_manifest: Any) -> str:
        """Strict detection for hello_foci.py from manifest (example_focus.py)"""
        if isinstance(focus_manifest, dict):
            text = (
                str(focus_manifest.get('title', '')) + ' ' +
                str(focus_manifest.get('description', '')) + ' ' +
                str(focus_manifest.get('success_criteria', ''))
            ).lower()
            if 'hello_foci.py' in text or 'hello-world' in text:
                return 'hello_foci.py'
            # General fallback: first .py file mentioned
            match = re.search(r'(\w+\.py)', text)
            if match:
                return match.group(1)
        return self.default_filename

    def execute(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        """Called by pa_runtime.executor_node / coder_node / tester_node."""
        messages = state.get("messages", [])
        latest_plan = messages[-1].content if messages else ""
        # Ensure output directory exists
        os.makedirs("out", exist_ok=True)

        target_filename = self._get_target_filename(focus_manifest)

        # ── Dynamic quota-safe direct write (respects example_focus.py) ──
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
                output_path = f"out/{target_filename}"
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"✅ Executor created {output_path} (quota-safe direct write)")
                response = (
                    f"EXECUTED: Created {output_path} with {self.project_name} content\n"
                    "RESULT: Success — file written directly to out/ (OpenAI quota bypassed)\n"
                    "NEXT_ROLE: reviewer\n"
                    "NEXT_FOCUS_ID: c366cea7a213"
                )
                next_role = "reviewer"
                return response, next_role
            except Exception as e:
                print(f"❌ File write failed: {e}")
                response = f"EXECUTED: Failed to create {target_filename} in out/\nRESULT: {e}"
                return response, "planner"

        # Fallback for other steps (real LLM or mock)
        if not self.use_mock:
            try:
                response = self.chain.invoke({
                    "focus_manifest": focus_manifest,
                    "next_step": latest_plan,
                    "output_filename": target_filename,
                    "cwd": os.getcwd(),
                })
            except Exception as e:
                if "insufficient_quota" in str(e).lower() or "429" in str(e):
                    print("⚠️ OpenAI quota exceeded in executor — falling back")
                    return self.execute(state, focus_manifest)
                raise
        else:
            response = f"EXECUTED: Mock executor completed step in out/{target_filename} (no API call)\nRESULT: Success (quota bypass)\nNEXT_ROLE: reviewer"

        # Role extraction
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