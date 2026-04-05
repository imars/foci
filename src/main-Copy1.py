# main.py
"""Foci Main Entry Point — Aligned with project.txt
Loads example_focus.yaml, starts PA runtime with real task query.
Upgraded with --mode pa|foci option for FociAgent self-improvement cycle.
"""
import yaml
from pathlib import Path
from src.runtime.pa_runtime import PARuntime
from dotenv import load_dotenv
import argparse

# New imports for FociAgent support (existing files only - no new files created)
from src.agents.foci_agent import FociAgent
from src.registry.skill_registry import SkillRegistry
from src.registry.agent_registry import AgentRegistry

load_dotenv(override=True)  # ← add this if missing

def main():
    parser = argparse.ArgumentParser(
        description="Foci Main Entry Point — supports PARuntime (default) or FociAgent self-improvement"
    )
    parser.add_argument(
        '--mode',
        choices=['pa', 'foci'],
        default='pa',
        help='Run mode: pa (default PARuntime) or foci (FociAgent self-improvement cycle)'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        default=None,
        help='Path to focus manifest YAML (defaults to example_focus.yaml or root-meta-foci-001.yaml for foci mode)'
    )
    args = parser.parse_args()

    print(f"🚀 Foci starting in {args.mode.upper()} mode")

    if args.mode == 'pa':
        # === ORIGINAL FUNCTIONALITY PRESERVED 100% (exact copy of provided code) ===
        manifest_path = Path(args.manifest) if args.manifest else Path("example_focus.yaml")
        if not manifest_path.exists():
            manifest_path = Path("examples/example_focus.yaml")
        if not manifest_path.exists():
            manifest_path = Path("example_focus.yaml")  # final fallback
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

    elif args.mode == 'foci':
        # === NEW: FociAgent self-improvement cycle (uses existing functional skills/agents) ===
        # Registries are functional per uploaded project files - no changes to their implementation
        skill_registry = SkillRegistry()
        agent_registry = AgentRegistry()

        foci_agent = FociAgent(skill_registry, agent_registry)

        # Load focus (prefers meta-focus for bootstrap, falls back gracefully)
        manifest_path = Path(args.manifest) if args.manifest else Path("focuses/root-meta-foci-001.yaml")
        if not manifest_path.exists():
            manifest_path = Path("example_focus.yaml")
        with open(manifest_path) as f:
            focus_data = yaml.safe_load(f)

        foci_agent.load_focus(focus_data)
        print(foci_agent.run_self_improvement_cycle())

if __name__ == "__main__":
    main()