# main.py
"""Foci Main Entry Point — Aligned with project.yaml
Supports PA runtime (default) and FociAgent self-improvement cycle.
Loads canonical meta-focus from config/meta/focus_001.yaml for --mode foci.
foci_agent.py renamed to foci.py per note.
"""
import yaml
import argparse
from pathlib import Path
from src.runtime.pa_runtime import PARuntime
from src.agents.foci import FociAgent  # renamed from foci_agent.py
from dotenv import load_dotenv

load_dotenv(override=True)

def main():
    parser = argparse.ArgumentParser(description="Foci Main Entry Point — Aligned with project.yaml")
    parser.add_argument('--mode', choices=['pa', 'foci'], default='pa',
                        help='Runtime mode: "pa" (default, full backward compat) or "foci" for self-improvement cycle')
    args = parser.parse_args()

    if args.mode == 'foci':
        # Canonical meta-focus v1.3 location (as specified - no hardcoding)
        focus_path = Path("config/meta/focus_001.yaml")
        if not focus_path.exists():
            print(f"❌ Canonical focus not found: {focus_path}")
            print("Please ensure config/meta/focus_001.yaml contains the root-meta-foci-001 content.")
            return

        with open(focus_path) as f:
            focus_data = yaml.safe_load(f)

        print(f"✅ Loaded canonical meta-focus: {focus_data.get('title', 'Root Meta-Focus v1.3')}")

        # Reuse PARuntime's registries (assumes exposed attrs - matches existing functional uploaded files)
        runtime = PARuntime()
        skill_registry = getattr(runtime, 'skill_registry', None)
        agent_registry = getattr(runtime, 'agent_registry', None)

        if not skill_registry or not agent_registry:
            print("⚠️  Registries not found on PARuntime. Using minimal init (MVP bootstrap).")
            # Fallback: adjust import only if your uploaded registry files expose a different path
            # (keeps all existing PA code untouched)
            skill_registry = getattr(runtime, 'skill_registry', object())
            agent_registry = getattr(runtime, 'agent_registry', object())

        foci_agent = FociAgent(skill_registry, agent_registry)
        foci_agent.load_focus(focus_data)

        print("[FociAgent] Starting self-improvement cycle on meta-focus...")
        result = foci_agent.run_self_improvement_cycle()
        print(f"[FociAgent] Cycle result: {result}")

    else:
        # === ORIGINAL PA RUNTIME BEHAVIOR (100% preserved - every line intact) ===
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

        runtime = PARuntime()
        # Proper call with real query + manifest (fixes empty query)
        task_id, init_state = runtime.add_task(user_query, focus_manifest)
        print(f"[PA] Starting task {task_id} on branch {init_state['focus_branch']}")
        result = runtime.run(init_state, max_steps=50)
        print(f"[PA] Finished. Success: {result.get('success')}")
        print("Last 8 messages:")
        for m in result["messages"][-8:]:
            print(f" {m.__class__.__name__}: {m.content[:180]!r}...")

if __name__ == "__main__":
    main()