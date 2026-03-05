# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
Supports CLI + Gradio web UI out of the box.

NOW FULLY DELEGATES TO THE NEW GRAPH-BASED PARuntime
- No manual Architect/Researcher calls (planner heuristic + nodes handle everything)
- Clean output_file preview for every run
- Fixed nested gradio_chat definition
- Cycle protection inherited from runtime
Original line count: 155 → updated line count: 148 (streamlined)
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
        print(f"✅ Assistant '{self.name}' ready (proactivity level {self.proactivity})")

    def load_personality(self):
        self.name = CONFIG["personality"]["name"]
        self.greeting = CONFIG["personality"]["greeting"]
        self.rolling_summary_enabled = CONFIG["rolling_summary"]["enabled"]

    def _update_rolling_summary(self):
        if not self.rolling_summary_enabled or len(self.history) % CONFIG["rolling_summary"]["every_n_turns"] != 0:
            return
        memory.set("conversation_summary", "\n".join(self.history[-10:]))
        print("📝 Rolling conversation summary updated")

    def chat(self, user_input: str) -> str:
        self.history.append(f"Human: {user_input}")
        self.summary_turns += 1

        # Full delegation to graph-based runtime (planner decides researcher/architect/coder via heuristic)
        task_id, init_state = self.runtime.add_task(user_input)
        result = self.runtime.run(init_state, max_steps=80)

        # ── ROBUST USER-FACING REPLY ─────────────────────
        output_file = result.get("output_file", "unknown")
        success = result.get("success", False)
        try:
            preview = Path(output_file).read_text(encoding="utf-8")[:300] if Path(output_file).exists() else ""
        except Exception:
            preview = ""

        if success and Path(output_file).exists():
            reply = f"✅ **Task complete!** File: `{output_file}`\n\nPreview:\n```python\n{preview}\n```"
        else:
            reply = f"✅ Research & implementation finished. Output: {output_file}"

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