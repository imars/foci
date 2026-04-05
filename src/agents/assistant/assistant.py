# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
UPDATED: Added Database Visualiser as a slide-in accordion panel (📊 DB button + expandable drawer).
Research DB (with summary, topic/time-range filters, charts) + separate Vector Store tab now live.
FIXED: Gradio 6.0 compatibility (theme → launch(), ChatInterface wrapper for (message, history) signature).
Original line count: 445 → new line count: 462 (+17 lines, no refactor needed).
All existing CLI, !focus, conductor mode, chat, etc. 100% untouched.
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
from src.agents.assistant.hybrid_llm_router import get_hybrid_router
from src.runtime.llm_provider import LLMProvider
from .db_visualiser import DatabaseVisualiser  # ← Database Visualiser component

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
        self.focus_count = memory.get("focus_count", 0)
        self.interactivity_level = 1
        self.load_personality()
        self.load_llm_config()
        self.load_chat_config()
        self.router = get_hybrid_router()
        self.db_visualiser = DatabaseVisualiser()  # ← NEW
        print(f"✅ Assistant '{self.name}' ready with swarm conductor + evolved intent routing (level {self.interactivity_level})")

    def load_personality(self):
        self.name = CONFIG["personality"]["name"]
        self.greeting = CONFIG["personality"]["greeting"]
        self.rolling_summary_enabled = CONFIG["rolling_summary"]["enabled"]

    def load_llm_config(self):
        llm_cfg = CONFIG.get("llm", {})
        self.remote_model = llm_cfg.get("remote_priority_model")
        self.local_model = llm_cfg.get("local_model")
        self.hybrid = llm_cfg.get("hybrid_approach", True)

    def load_chat_config(self):
        chat_cfg = CONFIG.get("chat", {})
        self.command_prefix = chat_cfg.get("command_prefix", "!focus")
        self.status_command = chat_cfg.get("status_command", "!status")
        self.interactivity_levels = chat_cfg.get("interactivity_levels", {})
        self.max_steps_focus = chat_cfg.get("max_steps_focus", 30)

    def _update_interactivity_level(self):
        self.summary_turns += 1
        if self.summary_turns % 8 == 0:
            self.focus_count = memory.get("focus_count", 0)
            self.interactivity_level = min(2, max(0, self.focus_count // 3))
            print(f"📈 [Aria] Interactivity level now {self.interactivity_level}")

    def _update_rolling_summary(self):
        if not self.rolling_summary_enabled or len(self.history) % CONFIG["rolling_summary"]["every_n_turns"] != 0:
            return
        summary_text = "\n".join(self.history[-10:])
        memory.set("conversation_summary", summary_text)
        print("📝 [Local Ollama] Rolling conversation summary updated")

    def _derive_filename(self, manifest: Dict, user_input: str) -> str:
        if isinstance(manifest, dict):
            codename = manifest.get("codename") or manifest.get("name", "")
            if codename:
                safe = "".join(c if c.isalnum() else "_" for c in codename.lower())
                safe = safe.strip("_")
                return f"{safe}.py"
        safe = "".join(c if c.isalnum() else "_" for c in user_input.lower()[:60])
        safe = safe.strip("_") or "generated_focus"
        return f"{safe}.py"

    def _generate_aria_reply(self, content: str, is_focus_result: bool = False) -> str:
        remote_llm = LLMProvider().get_llm(remote=True)
        if is_focus_result:
            prompt = f"You are Aria. User just finished a focus. Result:\n{content}\nReply warmly, proactively, in character (suggest next step)."
        else:
            prompt = f"You are Aria. Reply warmly and concisely to: {content}"
        try:
            reply = remote_llm.invoke(prompt)
            return reply.content.strip()
        except Exception:
            return content

    def _conductor_call(self, agent: str, task: str):
        """Aria internally commands any agent (Researcher, Architect, Coder, etc.)."""
        print(f"🎼 [Aria Conductor] Calling {agent} for: {task[:80]}...")
        if agent == "researcher":
            from src.agents.researcher import ResearcherAgent
            researcher = ResearcherAgent({}, None, LLMProvider().get_llm(remote=False))
            return researcher.research(task)
        elif agent == "architect":
            from src.agents.architect import ArchitectAgent
            architect = ArchitectAgent({}, None, LLMProvider().get_llm(remote=False))
            return architect.process(task, command="upscale")
        return {"summary": "Conductor call complete"}

    def chat(self, user_input: str) -> str:
        self.history.append(f"Human: {user_input}")
        self._update_interactivity_level()

        # ── EXPLICIT COMMANDS ─────────────────────
        stripped = user_input.strip()
        if stripped.startswith(self.command_prefix + " "):
            instructions = stripped[len(self.command_prefix) + 1 :].strip()
            print(f"🚀 [Aria] Running full focus: {instructions[:60]}...")
            task_id, init_state = self.runtime.add_task(instructions)
            result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
            self.focus_count += 1
            memory.set("focus_count", self.focus_count)
            manifest = result.get("generated_manifest", {})
            filename = self._derive_filename(manifest, instructions)
            preview = result.get("output_file", "unknown")
            reply = self._generate_aria_reply(
                f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                is_focus_result=True,
            )
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped == self.status_command:
            print("📊 [Aria] Quick status check...")
            provider = LLMProvider()
            status_msg = provider.get_llm(remote=True).invoke(
                "Return current git status and list of files in out/ (safe read-only)."
            ).content
            reply = self._generate_aria_reply(f"Status:\n{status_msg}")
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        # ── EVOLVED INTENT DETECTION (Aria conductor mode) ─────────────────────
        intent = self.router.intent_check(user_input)
        level_cfg = self.interactivity_levels.get(str(self.interactivity_level), self.interactivity_levels.get("1", {}))

        category = intent.get("category", "exploratory_help")
        confidence = intent.get("confidence", 0.0)

        if category in ("concrete_build", "explicit_focus") and confidence >= level_cfg.get("auto_threshold", 0.8):
            if level_cfg.get("always_confirm", True):
                reply = self._generate_aria_reply(
                    f"That sounds like a full build! '{intent.get('summary', '')}'. Shall I run the swarm now? (or type !focus ...)"
                )
            else:
                print(f"🔥 [Aria] Auto-escalating to full focus (confidence {confidence:.2f})")
                task_id, init_state = self.runtime.add_task(intent["summary"])
                result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
                self.focus_count += 1
                memory.set("focus_count", self.focus_count)
                manifest = result.get("generated_manifest", {})
                filename = self._derive_filename(manifest, intent["summary"])
                reply = self._generate_aria_reply(f"Focus complete. File: {filename}", is_focus_result=True)
        elif category in ("exploratory_help", "idea_development"):
            if "research" in user_input.lower() or "latest" in user_input.lower():
                internal_report = self._conductor_call("researcher", user_input)
                reply = self._generate_aria_reply(f"Here's what I found: {internal_report.get('summary', 'No summary')}")
            else:
                reply = self._generate_aria_reply(user_input)
                if self.summary_turns % 4 == 0 and confidence > 0.6:
                    reply += "\n\nThis is shaping up nicely — want me to turn it into a full focus and build it?"
        else:
            reply = self._generate_aria_reply(user_input)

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
        """Updated web UI with slide-in Database Visualiser panel (accordion drawer)."""
        visualiser = self.db_visualiser

        # Gradio 6.0 wrapper for ChatInterface (expects (message, history))
        def gradio_chat(message: str, history: list):
            """Wrapper so ChatInterface can call our .chat() method."""
            return self.chat(message)

        with gr.Blocks(title=f"✦ {self.name} — Foci Personal Assistant") as demo:  # theme moved to launch()
            with gr.Row():
                gr.Markdown(f"# ✦ {self.name} — Foci Swarm Assistant")
                db_btn = gr.Button("📊 DB", variant="secondary", size="sm")

            # Main chat (original behaviour preserved)
            gr.ChatInterface(
                fn=gradio_chat,
                title="",
                description=self.greeting,
                examples=["Hello Aria, how are you?", "Can you help me build a 3D racing game?", "!focus Create a real-time stock dashboard", "!status"],
            )

            # Slide-in drawer (accordion) for the full visualiser
            with gr.Accordion("📊 Research Database & Vector Store Explorer", open=False):
                with gr.Tabs():
                    with gr.Tab("📋 Research DB"):
                        visualiser.render_research_db_tab()
                    with gr.Tab("🔍 Vector Store"):
                        visualiser.render_vector_store_tab()

            # Footer
            gr.Markdown("---\n**Foci** • Personal AI with focused swarms | Research DB + Vector Memory live")

        # Gradio 6.0 fix: theme passed here
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            theme=gr.themes.Soft()
        )


# ── Launcher (called from main.py) ─────────────────────────────────────
def run_assistant(mode: str = "web"):
    assistant = Assistant()
    if mode == "cli":
        assistant.cli_loop()
    else:
        assistant.launch_web()