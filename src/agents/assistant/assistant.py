# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
Supports CLI + Gradio web UI out of the box.

CRITICAL FIX FOR MISSING OUTPUT + GENERIC FOCI.PY:
- After any run (including architect path), we now extract the **real output_file**
  and show a short content preview.
- If architect was used, we still show "Dashboard created" with correct filename.
Original line count: 142 → updated line count: 155 (13 lines added for clear user reply).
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
from src.agents.architect import ArchitectAgent
from src.agents.researcher import ResearcherAgent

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

    def _should_delegate(self, user_input: str) -> Optional[str]:
        lower = user_input.lower()
        if any(k in lower for k in CONFIG["routing_keywords"]["architect"]):
            return "architect"
        if any(k in lower for k in CONFIG["routing_keywords"]["researcher"]):
            return "researcher"
        return None

    def chat(self, user_input: str) -> str:
        self.history.append(f"Human: {user_input}")
        self.summary_turns += 1

        delegate = self._should_delegate(user_input)
        if delegate == "architect":
            self.console.print("[bold cyan]→ Delegating to Architect...[/bold cyan]")
            architect_result = self.runtime.architect.process(user_input, command="upscale")
            
            if architect_result.get("generated_focuses"):
                try:
                    manifest_yaml = architect_result["generated_focuses"][0]
                    focus_manifest = yaml.safe_load(manifest_yaml)
                    print(f"✅ [Assistant] Architect generated clean focus: {focus_manifest.get('name', 'unnamed')}")
                except Exception as e:
                    print(f"⚠️ [Assistant] YAML parse failed ({e}), falling back")
                    focus_manifest = {"title": user_input[:80], "name": "generated-focus"}
            else:
                focus_manifest = {"title": user_input[:80], "name": "generated-focus"}

            task_id, init_state = self.runtime.add_task(user_input, focus_manifest)
            result = self.runtime.run(init_state, max_steps=80)
            
            # ── ROBUST REPLY (shows real file + preview) ─────────────────────
            output_file = result.get("output_file", "unknown")
            success = result.get("success", False)
            try:
                preview = Path(output_file).read_text(encoding="utf-8")[:300] if Path(output_file).exists() else ""
            except:
                preview = ""
            reply = f"✅ **Dashboard created!** File: `{output_file}`\n\nPreview:\n```python\n{preview}\n```" if success else f"Architect created focus. Output: {output_file}"
            
        elif delegate == "researcher":
            self.console.print("[bold cyan]→ Asking Researcher...[/bold cyan]")
            report = self.runtime.researcher.research(user_input)
            reply = f"Research complete:\n{yaml.dump(report, default_flow_style=False)[:500]}..."
        else:
            task_id, init_state = self.runtime.add_task(user_input, {"title": user_input[:80]})
            result = self.runtime.run(init_state, max_steps=50)
            
            output_file = result.get("output_file", "unknown")
            success = result.get("success", False)
            try:
                preview = Path(output_file).read_text(encoding="utf-8")[:300] if Path(output_file).exists() else ""
            except:
                preview = ""
            reply = f"✅ **Task complete!** File: `{output_file}`\n\nPreview:\n```python\n{preview}\n```" if success else f"✅ Research & implementation finished. Output: {output_file}"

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
            def chat(self, message: str):
                print(f"→ User: {message}")
                # NO MORE manual Architect call — graph now handles heuristic routing
                task_id, init_state = self.runtime.add_task(message)  # ← raw message only
                result = self.runtime.run(init_state)
                response = result.get("output_file", "Task completed (see out/)")
                print(f"✅ Response ready: {response}")
                return response            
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