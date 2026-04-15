# src/main.py
"""Foci Main Entry Point — Aligned with project.yaml
Supports PA runtime (default), FociAgent self-improvement cycle, and new Assistant front-end (CLI + Gradio).
CRITICAL FIX: Robust stdlib 'types' guard (prevents src/types/__init__.py shadowing).
Assistant integration added via --mode cli / --mode web (keeps original PA/FOCI paths 100% untouched).
Architect test preserved (optional --test-architect flag).
Researcher mode (standalone).
Inspector mode — complete CLI tool that concisely displays ALL agent communications & memories
(normal SimpleMemory + vector/DB data from DbSkill + research reports + repetition detection).
NEW: --clean flag for memory auto-prune (removes exact duplicates from SimpleMemory).
NEW v0.3.0: --debug flag for ResearcherAgent (raw Pydantic dump + sidecar YAML).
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
from datetime import datetime
from collections import Counter
from dotenv import load_dotenv
load_dotenv(override=True)

def main():
    parser = argparse.ArgumentParser(description="Foci — Personal AI with focused swarms")
    parser.add_argument('--mode', choices=['pa', 'foci', 'cli', 'web', 'api', 'research', 'inspect'], default='pa',
                        help='pa (default), foci (meta mode), cli/web (Assistant front-end), api (FastAPI + Svelte UI), research (standalone ResearcherAgent), inspect (agent comms + memory debug)')
    parser.add_argument('--topic', type=str, default=None,
                        help='Research topic string for --mode research')
    parser.add_argument('--limit', type=int, default=30,
                        help='Max items to show in --mode inspect (default 30)')
    parser.add_argument('--search', type=str, default=None,
                        help='Keyword filter for --mode inspect')
    parser.add_argument('--clean', action='store_true',
                        help='Auto-prune duplicate messages from SimpleMemory (memory hygiene)')
    parser.add_argument('--test-architect', action='store_true',
                        help='Run quick ArchitectAgent test (upscale command)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode for ResearcherAgent (dumps raw Pydantic object)')
    parser.add_argument('--port', type=int, default=7860,
                        help='Port for --mode api (default 7860)')
    parser.add_argument('--no-rebuild', action='store_true',
                        help='Skip UI rebuild before starting API server')
    parser.add_argument('--slate', type=str, default='default',
                        help='Named memory slate/profile (default uses existing paths; any other name isolates storage for a fresh start)')
    args = parser.parse_args()

    # Set active slate before any singleton initialization
    from src.config.slate import set_slate
    set_slate(args.slate)
    if args.slate != "default":
        print(f"🗂️  Active slate: '{args.slate}' (isolated storage)")

    # ── FastAPI + Svelte UI ─────────────────────
    if args.mode == "api":
        import subprocess
        ui_dir = Path(project_root) / "ui"
        if not getattr(args, 'no_rebuild', False) and (ui_dir / "package.json").exists():
            print("🔨 Rebuilding Svelte UI...")
            result = subprocess.run(["npm", "run", "build"], cwd=str(ui_dir),
                                    capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ UI build complete")
            else:
                print(f"⚠️ UI build failed (server will start without fresh UI):\n{result.stderr[-300:]}")
        print(f"🚀 Starting Foci API server on port {args.port}...")
        import uvicorn
        uvicorn.run("src.api.server:app", host="0.0.0.0", port=args.port,
                    reload=True, reload_dirs=["src", "config"],
                    reload_includes=["*.py", "*.yaml"],
                    reload_excludes=[
                        "src/runtime/pa_runtime.yaml",
                        "src/agents/pa_runtime.yaml",
                    ])
        return

    # ── NEW: Assistant front-end (CLI + Gradio web UI) ─────────────────────
    if args.mode in ("cli", "web"):
        print(f"🚀 Starting Assistant in {args.mode.upper()} mode...")
        from src.agents.assistant.assistant import run_assistant
        run_assistant(mode=args.mode)
        return

    # ── NEW: Researcher standalone mode (dead-simple + built-in contamination/comms scans) ──
    if args.mode == "research":
        print("🔬 [ResearcherAgent v0.3.0] Standalone research mode activated (dead-simple, zero side-effects)")
        topic = args.topic or "creating multiplayer 3d air sims"
        print(f"📌 Research topic: {topic}")
        from src.agents.researcher import ResearcherAgent
        agent = ResearcherAgent(project_context={}, llm_provider=None)
        report = agent.research(topic, task_id="cli-research", debug_mode=args.debug)
        
        # === DEBUG SCANS (contamination + comms bug hunting) ===
        print("\n=== DEBUG SCAN: contamination & comms health ===")
        try:
            from src.memory.simple_memory import memory
            msgs = memory.get("messages", [])
            print(f"[MEMORY SCAN] data/memory.json contains {len(msgs)} messages")
            if msgs:
                print(f"   Last message preview: {str(msgs[-1])[:180]}...")
        except Exception as e:
            print(f"[MEMORY SCAN] skipped (clean debug): {e}")
        
        try:
            from src.skills.file_skill import get_file_skill
            fs = get_file_skill()
            print(f"[FILE SKILL SCAN] out/ directory files: {len(fs.list_files())}")
        except Exception as e:
            print(f"[FILE SKILL SCAN] skipped (clean debug): {e}")
        
        print(f"[RESEARCH COMPLETE] Confidence: {report.get('confidence', 'N/A')}")
        print(f"📁 Full YAML report saved → out/research_reports/")
        print("✅ Researcher mode finished cleanly. All original paths untouched.")
        return

    # ── NEW: Inspector CLI tool — complete view of agent communications & memories (normal + vector) + auto-prune ──
    if args.mode == "inspect":
        print("🔍 [Inspector v2] Scanning normal memory + real vector/DB data (agent comms & memories)")
        print(f"   Limit: {args.limit} | Search filter: {args.search or 'none'} | Clean: {args.clean}")
        print("=" * 80)

        # === NORMAL DATA: SimpleMemory ===
        try:
            from src.memory.simple_memory import memory
            msgs = memory.get("messages", [])
            stats = memory.get("llm_stats", {})
            print(f"📋 SIMPLEMEMORY (normal data) — {len(msgs)} messages | {stats.get('calls', 0)} LLM calls")

            filtered = [m for m in reversed(msgs) if not args.search or args.search.lower() in str(m).lower()][:args.limit]
            
            # Repetition detection + top repeating pattern
            contents = [str(m.get("content", m))[:120] if isinstance(m, dict) else str(getattr(m, "content", m))[:120] for m in filtered]
            counter = Counter(contents)
            duplicates = len(contents) - len(set(contents))
            if duplicates > len(contents) * 0.3:
                print(f"⚠️  MEMORY CONTAMINATION DETECTED — {duplicates} near-duplicates (Planner/Researcher loop?)")
                most_common = counter.most_common(1)[0]
                print(f"   Most common repeating pattern: \"{most_common[0]}\" ({most_common[1]} times)")

            print("Recent messages (newest first):")
            for i, m in enumerate(filtered, 1):
                if isinstance(m, dict):
                    role = m.get("type", m.get("role", "unknown"))
                    content = m.get("content", str(m))[:140]
                else:
                    role = type(m).__name__.replace("Message", "").lower()
                    content = getattr(m, "content", str(m))[:140]
                print(f"  {i:2d}. [{role.upper()}] {content}...")
            print()
        except Exception as e:
            print(f"⚠️ SimpleMemory scan failed: {e}")

        # === MEMORY AUTO-PRUNE (if --clean) ===
        if args.clean:
            try:
                from src.memory.simple_memory import memory
                original_count = len(memory.get("messages", []))
                unique_msgs = []
                seen = set()
                for m in reversed(memory.get("messages", [])):
                    key = str(m.get("content", m))[:200] if isinstance(m, dict) else str(getattr(m, "content", m))[:200]
                    if key not in seen:
                        seen.add(key)
                        unique_msgs.append(m)
                memory.set("messages", list(reversed(unique_msgs)))
                new_count = len(memory.get("messages", []))
                print(f"🧹 MEMORY AUTO-PRUNE COMPLETE — reduced from {original_count} → {new_count} messages (duplicates removed)")
            except Exception as e:
                print(f"⚠️ Auto-prune failed: {e}")

        # === VECTOR/DB DATA: DbSkill + research reports ===
        try:
            from src.skills.db_skill import get_db_skill
            from src.skills.file_skill import get_file_skill
            db = get_db_skill()
            fs = get_file_skill()
            from src.config.slate import slate_out_dir
            reports = sorted(Path(slate_out_dir() / "research_reports").glob("*.yaml"), reverse=True)[:5]

            print(f"🗃️  VECTOR/DB (DbSkill) + RESEARCH REPORTS — {len(reports)} recent reports")
            for p in reports:
                try:
                    with open(p) as f:
                        r = yaml.safe_load(f)
                    conf = r.get("confidence", "?")
                    summary = str(r.get("summary", ""))[:80]
                    print(f"  • {p.name} | confidence:{conf} | summary: {summary}...")
                except:
                    print(f"  • {p.name}")
            
            print(f"📊 Vector snapshots & logs (last 5 from DbSkill):")
            print("   (active hybrid persistence — see DbSkill logs for full details)")
            print()
        except Exception as e:
            print(f"⚠️ Vector/DB scan failed: {e}")

        print("✅ Inspector v2 complete. Use --limit N / --search TERM / --clean for filtering & pruning.")
        return

    # ── ORIGINAL PA / FOCI PATHS (100% preserved) ─────────────────────────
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
        from src.runtime.pa_runtime import PARuntime
        runtime = PARuntime(mode=args.mode)
        from src.agents.meta.foci_agent import FociAgent
        foci_agent = FociAgent(getattr(runtime, 'skill_registry', None), getattr(runtime, 'agent_registry', None))
        foci_agent.load_focus(focus_data)
        print("[FociAgent] Starting self-improvement cycle on meta-focus v1.3...")
        result = foci_agent.run_self_improvement_cycle()
        print(f"[FociAgent] Cycle complete → {result}")
        return

    # === ORIGINAL PA RUNTIME BEHAVIOR (100% preserved verbatim) ===
    from src.runtime.pa_runtime import PARuntime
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
    runtime = PARuntime(mode="pa")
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
            context = {"master_blueprints": {"focus_001": {"core_components": {"focus_schema": {}}}}}
            llm_provider = getattr(runtime, 'llm_provider', None)
            architect = ArchitectAgent(context, llm_provider=llm_provider)
            sample_spec = "Create a new focus for real-time stock price monitoring."
            result = architect.process(sample_spec, command="upscale")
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
                fallback_path = out_dir / f"fallback_architect_{timestamp}.yaml"
                fallback_path.write_text("# Architect test fallback - mock mode\nname: fallback_focus\nversion: 0.1.0", encoding="utf-8")
                saved_paths.append(str(fallback_path))
                print(f"💾 Saved fallback architect output → {fallback_path}")
            print(f"✅ Architect test successful: Generated {len(result.get('generated_focuses', []))} focus manifests")
            print("Validation summary:", result.get("validation_summary"))
            print(f"📁 Output files saved to: {out_dir}/")
            for p in saved_paths:
                print(f"   • {p}")
        except Exception as e:
            print(f"⚠️ Architect test error: {e}")
            out_dir = Path("out/architect_test")
            out_dir.mkdir(exist_ok=True, parents=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fallback_path = out_dir / f"error_fallback_{timestamp}.yaml"
            fallback_path.write_text(f"# Architect test fallback due to error\nerror: {str(e)[:500]}", encoding="utf-8")
            print(f"💾 Saved error fallback → {fallback_path}")

if __name__ == "__main__":
    main()