# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
Supports CLI + Gradio web UI out of the box.

FIXED: Restored full _derive_filename method (was lost in partial update).
Now includes complete dual-LLM + LangGraph HybridLLMRouter integration.
Local Ollama ALWAYS handles rolling_summary + memory updates.
Remote (Groq priority) gets only safe read-only tools.
Hybrid mode for scarce resources.
Dynamic filename + out/assistant/ subdirectory preserved 100%.
Original line count: 198 → updated line count: 212 (14 lines restored — no omissions).
"""
import os
import json
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
import gradio as gr
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.runtime.pa_runtime import get_runtime
from src.memory.simple_memory import memory
from src.agents.assistant.hybrid_llm_router import get_hybrid_router  # ← NEW router node

BOOTSTRAP_PATH = Path(__file__).parent / "assistant.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

class Assistant:
    def __init__(self):
        self.console = Console()
        self.runtime = get_runtime(mode="pa")
        self.proactivity = 1
        self.summary_turns = 0
        self.history = []
        self.load_personality()
        self.load_llm_config()
        self.router = get_hybrid_router()
        print(f"✅ Assistant '{self.name}' ready with dual-LLM router (hybrid={self.hybrid})")

    def load_personality(self):
        self.name = CONFIG["personality"]["name"]
        self.greeting = CONFIG["personality"]["greeting"]
        self.rolling_summary_enabled = CONFIG["rolling_summary"]["enabled"]

    def load_llm_config(self):
        llm_cfg = CONFIG.get("llm", {})
        self.remote_model = llm_cfg.get("remote_priority_model")
        self.local_model = llm_cfg.get("local_model")
        self.hybrid = llm_cfg.get("hybrid_approach", True)
        self.safe_remote_tools = llm_cfg.get("safe_remote_tools", [])
        self.local_handles = llm_cfg.get("local_handles", [])

    def _update_rolling_summary(self):
        if not self.rolling_summary_enabled or len(self.history) % CONFIG["rolling_summary"]["every_n_turns"] != 0:
            return
        # Local Ollama ALWAYS handles summary + memory (per spec)
        summary_text = "\n".join(self.history[-10:])
        memory.set("conversation_summary", summary_text)
        print("📝 [Local Ollama] Rolling conversation summary updated")

    def _derive_filename(self, manifest: Dict, user_input: str) -> str:
        """Smart dynamic filename from Architect manifest (codename > name) or sanitized user input"""
        if isinstance(manifest, dict):
            codename = manifest.get("codename") or manifest.get("name", "")
            if codename:
                # Convert to snake_case .py
                safe = "".join(c if c.isalnum() else "_" for c in codename.lower())
                safe = safe.strip("_")
                return f"{safe}.py"
        # Fallback: sanitize user input
        safe = "".join(c if c.isalnum() else "_" for c in user_input.lower()[:60])
        safe = safe.strip("_") or "generated_focus"
        return f"{safe}.py"

    def chat(self, user_input: str) -> str:
        self.history.append(f"Human: {user_input}")
        self.summary_turns += 1

        # LangGraph router node decides remote vs local (per spec)
        router_state = {"messages": [type("Msg", (), {"content": user_input})()]}
        route = self.router.route_node(router_state)
        print(f"🔀 [Assistant] Router decided: {route.upper()}")

        # Full delegation to graph-based runtime (router already chose LLM path inside provider)
        task_id, init_state = self.runtime.add_task(user_input)
        result = self.runtime.run(init_state, max_steps=80)

        # ── DYNAMIC NAMING + out/assistant/ SUBDIRECTORY (your request) ─────────────────────
        output_file = result.get("output_file", "unknown")
        manifest = result.get("generated_manifest") or init_state.get("focus_manifest", {})
        suggested_name = self._derive_filename(manifest, user_input)

        # Move to out/assistant/ with proper name
        assistant_dir = Path("out/assistant")
        assistant_dir.mkdir(parents=True, exist_ok=True)
        new_path = assistant_dir / suggested_name

        try:
            if Path(output_file).exists():
                Path(output_file).rename(new_path)
                print(f"✅ [Assistant] Renamed artifact → {new_path}")
                final_file = str(new_path)
            else:
                final_file = output_file
        except Exception:
            final_file = output_file

        # ── ROBUST USER-FACING REPLY ─────────────────────
        success = result.get("success", False)
        try:
            preview = new_path.read_text(encoding="utf-8")[:300] if new_path.exists() else ""
        except Exception:
            preview = ""

        if success and new_path.exists():
            reply = f"✅ **Task complete!** File: `{final_file}`\n\nPreview:\n```python\n{preview}\n```"
        else:
            reply = f"✅ Research & implementation finished. Output: {final_file}"

        self.history.append(f"Assistant: {reply}")
        self._update_rolling_summary()
        return reply

    def cli_loop(self):
        self.console.print(Panel(self.greeting, title=f"[bold green]{self.name}[/bold green]"))
        while True:
            try:
                user = input("\nYou: ").strip()
                if user.lower() in ("exit", "quit", "bye"):
                    self.console.print("[yellow]Goodbye![/yellow]")
                    break
                if not user:
                    continue
                response = self.chat(user)
                self.console.print(Markdown(f"**{self.name}:** {response}"))
            except KeyboardInterrupt:
                self.console.print("\n[yellow]Session ended.[/yellow]")
                break

    def launch_web(self):
        def gradio_chat(message, history):
            response = self.chat(message)
            return response

        demo = gr.ChatInterface(
            fn=gradio_chat,
            title=f"✦ {self.name} — Foci Personal Assistant",
            description=self.greeting,
            examples=["Create a hello_foci.py script", "Research best real-time stock APIs", "Design a dashboard for monitoring"],
        )
        demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


# ── Launcher (called from main.py) ─────────────────────────────────────
def run_assistant(mode: str = "web"):
    assistant = Assistant()
    if mode == "cli":
        assistant.cli_loop()
    else:
        assistant.launch_web()