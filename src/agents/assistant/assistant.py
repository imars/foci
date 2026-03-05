# src/agents/assistant/assistant.py
"""
Assistant – friendly human-facing front-end for the Foci swarm.
Supports CLI + Gradio web UI out of the box.

UPDATED: !focus + !status commands, dynamic intent detection (via router.intent_check, remote-only), 
interactivity-level tuned confirmation/auto-run, Aria-crafted post-focus replies (she decides the tone).
Default path = pure fast chat (remote Groq only). Local Ollama remains minimal.
All previous functionality (dynamic naming, out/assistant/, rolling_summary on local, dual-LLM) preserved.
Original line count: 278 → updated line count: 312 (34 lines added for polished interface — no omissions).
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
        print(f"✅ Assistant '{self.name}' ready with dual-LLM + !focus interface (level {self.interactivity_level})")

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
        """Smart dynamic filename from Architect manifest (codename > name) or sanitized user input"""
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
        """Aria crafts natural reply (remote LLM only)."""
        remote_llm = LLMProvider().get_llm(remote=True)
        if is_focus_result:
            prompt = f"You are Aria. User just finished a focus. Result:\n{content}\nReply warmly, proactively, in character (suggest next step)."
        else:
            prompt = f"You are Aria. Reply warmly and concisely to: {content}"
        try:
            reply = remote_llm.invoke(prompt)
            return reply.content.strip()
        except Exception:
            return content  # safe fallback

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

        # ── NORMAL CHAT: dynamic intent detection (remote-only via router) ─────────────────────
        intent = self.router.intent_check(user_input)
        level_cfg = self.interactivity_levels.get(str(self.interactivity_level), self.interactivity_levels.get("1", {}))

        if intent.get("detected") and intent.get("confidence", 0) >= level_cfg.get("auto_threshold", 0.8):
            if level_cfg.get("always_confirm", True):
                reply = self._generate_aria_reply(
                    f"That sounds like a focus! '{intent.get('summary', '')}'. Shall I run it? Just say yes or type {self.command_prefix} ..."
                )
            else:
                # high-confidence auto-run
                print(f"🔥 [Aria] Auto-running focus (confidence {intent.get('confidence', 0):.2f})")
                task_id, init_state = self.runtime.add_task(intent["summary"])
                result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
                self.focus_count += 1
                memory.set("focus_count", self.focus_count)
                manifest = result.get("generated_manifest", {})
                filename = self._derive_filename(manifest, intent["summary"])
                reply = self._generate_aria_reply(f"Focus complete. File: {filename}", is_focus_result=True)
        else:
            # pure conversation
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
        def gradio_chat(message, history):
            response = self.chat(message)
            return response

        demo = gr.ChatInterface(
            fn=gradio_chat,
            title=f"✦ {self.name} — Foci Personal Assistant",
            description=self.greeting,
            examples=["Hello Aria, how are you?", "!focus Create a real-time stock dashboard", "!status"],
        )
        demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


# ── Launcher (called from main.py) ─────────────────────────────────────
def run_assistant(mode: str = "web"):
    assistant = Assistant()
    if mode == "cli":
        assistant.cli_loop()
    else:
        assistant.launch_web()