# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
Supports CLI + Gradio web UI out of the box.
FIX: Removed unsupported 'theme' argument from ChatInterface (compatibility fix for all Gradio versions).
Maintains rolling conversation summary + configurable proactivity.
Automatically delegates to Architect / Researcher when needed.
Completely non-intrusive to pa_runtime.py.

CRITICAL FIX: Architect path now extracts clean focus_manifest dict from architect_result["generated_focuses"][0],
uses runtime.add_task() for proper git-branch / initial_state setup, and passes higher max_steps=80.
This eliminates the malformed focus_manifest that was causing endless planner→coder→tester→executor routing loops.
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
        self.proactivity = 1  # default from yaml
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
            
            # FIXED: extract clean manifest dict (architect returns {"generated_focuses": [yaml_str, ...], ...})
            if architect_result.get("generated_focuses"):
                try:
                    manifest_yaml = architect_result["generated_focuses"][0]
                    focus_manifest = yaml.safe_load(manifest_yaml)
                    print(f"✅ [Assistant] Architect generated clean focus: {focus_manifest.get('name', 'unnamed')}")
                except Exception as e:
                    print(f"⚠️ [Assistant] YAML parse failed ({e}), falling back to generic")
                    focus_manifest = {"title": user_input[:80], "name": "generated-focus"}
            else:
                focus_manifest = {"title": user_input[:80], "name": "generated-focus"}

            # Use standard add_task path (git branch, message dedup, proper initial_state)
            task_id, init_state = self.runtime.add_task(user_input, focus_manifest)
            result = self.runtime.run(init_state, max_steps=80)  # higher limit for architect-generated focuses
            
            reply = f"Architect created focus '{focus_manifest.get('name', 'new_focus')}'. {result.get('output_file', 'Done')}"
            
        elif delegate == "researcher":
            self.console.print("[bold cyan]→ Asking Researcher...[/bold cyan]")
            report = self.runtime.researcher.research(user_input)
            reply = f"Research complete:\n{yaml.dump(report, default_flow_style=False)[:500]}..."
        else:
            # Normal flow (unchanged)
            task_id, init_state = self.runtime.add_task(user_input, {"title": user_input[:80]})
            result = self.runtime.run(init_state, max_steps=50)
            reply = f"✅ Task complete! Output: {result.get('output_file', 'unknown')}"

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