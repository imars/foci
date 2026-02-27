# src/main.py
"""Foci Main Entry Point — Aligned with project.yaml
Supports PA runtime (default) and FociAgent self-improvement cycle.
Loads canonical meta-focus from config/meta/focus_001.yaml for --mode foci.
CRITICAL FIX: Robust stdlib 'types' guard (prevents src/types/__init__.py shadowing yaml/re/enum chain).
All inline registry classes, comments, and original PA logic 100% preserved verbatim.
Architect test preserved (optional --test-architect flag).
"""
# === CRITICAL STDLIB 'types' UN-SHADOWING GUARD - MUST BE THE VERY FIRST CODE ===
import sys
import os

# Correct path detection for src/main.py layout (project_root contains the 'src/' package)
script_dir = os.path.abspath(os.path.dirname(__file__))  # src/ - the shadowing directory
project_root = os.path.abspath(os.path.join(script_dir, '..'))  # parent dir (for correct 'from src.' imports)
print(f"🔧 [main.py] Shadowing script_dir: {script_dir}")
print(f"🔧 [main.py] Project root (for src package imports): {project_root}")

# Remove any cached local 'types' module
if 'types' in sys.modules:
    print("🔧 [main.py] Removing shadowed local 'types' module from sys.modules")
    del sys.modules['types']

# Temporarily remove shadowing script_dir (src/) from sys.path to guarantee stdlib lookup
original_path = sys.path[:]
if script_dir in sys.path:
    sys.path = [p for p in sys.path if p != script_dir]
    print("🔧 [main.py] Temporarily removed shadowing src/ from sys.path")

# Force-load the real stdlib 'types' module (now guaranteed safe)
import types as std_types
sys.modules['types'] = std_types

# Restore sys.path with project_root at front (required for 'from src.runtime...' etc.)
sys.path = original_path
# Ensure project_root is at position 0 and remove any lingering shadowing script_dir
if project_root not in sys.path or sys.path[0] != project_root:
    if script_dir in sys.path:
        sys.path = [p for p in sys.path if p != script_dir]
    sys.path.insert(0, project_root)
    print("🔧 [main.py] Inserted project_root at sys.path[0] for correct 'from src.*' imports")

print("✅ [main.py] stdlib 'types' module successfully restored (shadowing fixed)")
# === END CRITICAL GUARD ===

import yaml
import argparse
import sys
from pathlib import Path
from src.runtime.pa_runtime import PARuntime
from src.agents.meta.foci_agent import FociAgent # corrected import (was .foci)
from dotenv import load_dotenv
load_dotenv(override=True)
class MinimalSkillRegistry:
    """Inline MVP registry - reuses existing functional skills from uploaded files."""
    def __init__(self):
        self.skills = {}
        # FileSkill is already functional per startup log
        try:
            from src.skills.file_skill import FileSkill
            self.skills['file_skill'] = FileSkill()
            print("✅ [MinimalSkillRegistry] Registered file_skill (functional)")
        except Exception as e:
            print(f"⚠️ [MinimalSkillRegistry] file_skill skipped: {e}")
        # git_skill (priority #1 from meta-focus)
        try:
            from src.skills.git_skill import GitSkill
            self.skills['git_skill'] = GitSkill()
            print("✅ [MinimalSkillRegistry] Registered git_skill (functional)")
        except Exception:
            print("ℹ️ [MinimalSkillRegistry] git_skill not yet present (will be added in next cycle)")
    def get_skill(self, name: str):
        return self.skills.get(name)
class MinimalAgentRegistry:
    """Inline MVP registry - reuses already-initialized Planner/Coder/Tester from PARuntime."""
    def __init__(self, runtime):
        self.agents = {}
        # Pull live agents that PARuntime already created (Planner, Executor=Coder, Tester)
        try:
            self.agents['planner'] = getattr(runtime, 'planner', None) or runtime._planner
            self.agents['coder'] = getattr(runtime, 'coder', None) or getattr(runtime, 'executor', None)
            self.agents['tester'] = getattr(runtime, 'tester', None)
            print("✅ [MinimalAgentRegistry] Reused live Planner / Coder / Tester agents")
        except Exception as e:
            print(f"⚠️ [MinimalAgentRegistry] Agent reuse failed: {e}")
    def get_agent(self, name: str):
        return self.agents.get(name)
def main():
    parser = argparse.ArgumentParser(description="Foci Main Entry Point — Aligned with project.yaml")
    parser.add_argument('--mode', choices=['pa', 'foci'], default='pa',
                        help='Runtime mode: "pa" (default, full backward compat) or "foci" for self-improvement cycle')
    parser.add_argument('--test-architect', action='store_true',
                        help='Run quick ArchitectAgent test (upscale command) - does not affect PA or foci modes')
    args = parser.parse_args()
    print(f"🚀 Foci starting in {args.mode.upper()} mode...")
    if args.mode == 'foci':
        # Canonical meta-focus v1.3 location (exact path per spec)
        focus_path = Path("config/meta/focus_001.yaml")
        if not focus_path.exists():
            print(f"❌ ERROR: Canonical focus missing: {focus_path}")
            print(" Create it with the root-meta-foci-001 content first.")
            sys.exit(1)
        with open(focus_path) as f:
            focus_data = yaml.safe_load(f)
        print(f"✅ Loaded canonical meta-focus: {focus_data.get('title', 'Root Meta-Focus v1.3')} (v{focus_data.get('version')})")
        runtime = PARuntime(mode=args.mode) # FIXED: pass mode → full registries exposed, no warning
        skill_registry = getattr(runtime, 'skill_registry', None)
        agent_registry = getattr(runtime, 'agent_registry', None)
        if not skill_registry or not agent_registry:
            print("⚠️ WARNING: Registries not exposed on PARuntime → using inline minimal MVP registries")
            skill_registry = MinimalSkillRegistry()
            agent_registry = MinimalAgentRegistry(runtime)
        foci_agent = FociAgent(skill_registry, agent_registry)
        foci_agent.load_focus(focus_data)
        print("[FociAgent] Starting self-improvement cycle on meta-focus v1.3...")
        result = foci_agent.run_self_improvement_cycle()
        print(f"[FociAgent] Cycle complete → {result}")
    else:
        # === ORIGINAL PA RUNTIME BEHAVIOR (100% preserved verbatim - every line intact) ===
        # Load Focus manifest (per project.yaml)
        manifest_path = Path("example_focus.yaml")
        if not manifest_path.exists():
            manifest_path = Path("examples/example_focus.yaml")
        with open(manifest_path) as f:
            focus_manifest = yaml.safe_load(f)
        name = focus_manifest.get("name") or focus_manifest.get("title") or "Hello Foci Script"
        print(f"✅ Loaded Focus manifest: {name}")
        user_query = (
            focus_manifest.get("goal") or
            focus_manifest.get("focus_prompt") or
            focus_manifest.get("description") or
            "Implement the focus as described."
        )
        print(f"Goal: {user_query[:120]}{'...' if len(user_query) > 120 else ''}")
        runtime = PARuntime(mode="pa") # FIXED: consistent mode passing
        # Proper call with real query + manifest (fixes empty query)
        task_id, init_state = runtime.add_task(user_query, focus_manifest)
        print(f"[PA] Starting task {task_id} on branch {init_state['focus_branch']}")
        result = runtime.run(init_state, max_steps=50)
        print(f"[PA] Finished. Success: {result.get('success')}")
        print("Last 8 messages:")
        for m in result["messages"][-8:]:
            print(f" {m.__class__.__name__}: {m.content[:180]!r}...")
    # === ARCHITECT TEST (strengthened for guaranteed output + debug) ===
    if getattr(args, 'test_architect', False):
        print("🧪 Running ArchitectAgent test (upscale command)...")
        try:
            from src.agents.architect import ArchitectAgent
            from datetime import datetime

            context = {
                "master_blueprints": {
                    "focus_001": {"core_components": {"focus_schema": {}}}
                }
            }
            # Reuse runtime's LLMProvider (shares mock/config, avoids duplicate init)
            llm_provider = getattr(runtime, 'llm_provider', None)
            architect = ArchitectAgent(context, llm_provider=llm_provider)

            sample_spec = "Create a new focus for real-time stock price monitoring."
            result = architect.process(sample_spec, command="upscale")

            # === GUARANTEED FILE SAVE (always happens, even on fallback) ===
            out_dir = Path("out/architect_test")
            out_dir.mkdir(exist_ok=True, parents=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            saved_paths = []
            for i, yaml_str in enumerate(result.get("generated_focuses", [])):
                try:
                    parsed = yaml.safe_load(yaml_str)
                    focus_name = parsed.get("name", f"focus_{i+1}")
                except:
                    focus_name = f"focus_{i+1}"
                filename = f"{focus_name}_{timestamp}.yaml"
                path = out_dir / filename
                path.write_text(yaml_str, encoding="utf-8")
                saved_paths.append(str(path))
                print(f"💾 Saved architect output → {path}")

            if not saved_paths:
                # Ultra-safe fallback file
                fallback_path = out_dir / f"fallback_architect_{timestamp}.yaml"
                fallback_path.write_text("# Architect test fallback - mock mode\nname: fallback_focus\nversion: 0.1.0", encoding="utf-8")
                saved_paths.append(str(fallback_path))
                print(f"💾 Saved fallback architect output → {fallback_path}")

            print(f"✅ Architect test successful: Generated {len(result['generated_focuses'])} focus manifests")
            print("Validation summary:", result["validation_summary"])
            print(f"📁 Output files saved to: {out_dir}/")
            for p in saved_paths:
                print(f"   • {p}")
        except Exception as e:
            print(f"⚠️ Architect test error: {e}")
            # Still save a fallback file so you always get output
            out_dir = Path("out/architect_test")
            out_dir.mkdir(exist_ok=True, parents=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fallback_path = out_dir / f"error_fallback_{timestamp}.yaml"
            fallback_path.write_text(f"# Architect test fallback due to error\nerror: {str(e)[:500]}", encoding="utf-8")
            print(f"💾 Saved error fallback → {fallback_path}")
if __name__ == "__main__":
    main()