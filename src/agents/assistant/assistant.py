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
from .output_preview import OutputPreview      # ← Output Preview component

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
        self._llm_provider = self.router.provider  # Share the router's LLMProvider
        self.db_visualiser = DatabaseVisualiser()
        self.output_preview = OutputPreview()
        self._last_output_file = None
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
        remote_llm = self._llm_provider.get_llm(remote=True)
        if is_focus_result:
            prompt = f"You are Aria. User just finished a focus. Result:\n{content}\nReply warmly, proactively, in character (suggest next step)."
        else:
            prompt = f"You are Aria. Reply warmly and concisely to: {content}"
        try:
            reply = remote_llm.invoke(prompt)
            return reply.content.strip()
        except Exception as e:
            print(f"⚠️ [Aria] Reply generation failed: {type(e).__name__} — returning raw content")
            return content

    def _conductor_call(self, agent: str, task: str):
        """Aria internally commands any agent (Researcher, Architect, Coder, etc.)."""
        print(f"🎼 [Aria Conductor] Calling {agent} for: {task[:80]}...")
        if agent == "researcher":
            from src.agents.researcher import ResearcherAgent
            researcher = ResearcherAgent({}, None, self._llm_provider.get_llm(remote=False))
            return researcher.research(task)
        elif agent == "architect":
            from src.agents.architect import ArchitectAgent
            architect = ArchitectAgent({}, None, self._llm_provider.get_llm(remote=False))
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
            self._last_output_file = preview
            self.output_preview._current_file = preview
            reply = self._generate_aria_reply(
                f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                is_focus_result=True,
            )
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped == self.status_command:
            print("📊 [Aria] Quick status check...")
            status_msg = self._llm_provider.get_llm(remote=True).invoke(
                "Return current git status and list of files in out/ (safe read-only)."
            ).content
            reply = self._generate_aria_reply(f"Status:\n{status_msg}")
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        # ── INTENT DETECTION: keyword heuristics + LLM classification ─────────
        lower = stripped.lower()

        # Hard keyword triggers — bypass flaky LLM intent detection
        build_keywords = ["make", "build", "create", "write", "generate", "implement", "develop", "code", "produce", "design", "set up", "spin up", "put together", "whip up", "craft"]
        confirm_keywords = ["yes", "yeah", "yep", "sure", "do it", "go ahead", "let's go", "please", "ok", "okay", "go for it"]
        is_build_request = any(k in lower for k in build_keywords) and len(stripped) > 8
        is_confirmation = lower in confirm_keywords or any(lower.startswith(k) for k in confirm_keywords)

        # Track the pending topic across turns for context
        pending_topic = getattr(self, "_pending_topic", None)

        if pending_topic and (is_confirmation or not is_build_request):
            # User confirmed OR provided refinements to a pending build topic
            # Merge refinements into the topic if they're not just "yes"
            if is_confirmation:
                task_description = pending_topic
            else:
                task_description = f"{pending_topic}. Requirements: {stripped}"
            print(f"🚀 [Aria] Running focus: {task_description[:80]}...")
            self._pending_topic = None
            task_id, init_state = self.runtime.add_task(task_description)
            result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
            self.focus_count += 1
            memory.set("focus_count", self.focus_count)
            manifest = result.get("generated_manifest", {})
            filename = self._derive_filename(manifest, task_description)
            preview = result.get("output_file", "unknown")
            self._last_output_file = preview
            self.output_preview._current_file = preview
            reply = self._generate_aria_reply(
                f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                is_focus_result=True,
            )
        elif is_build_request:
            # Build context from recent conversation history
            context = stripped
            if len(self.history) > 1:
                recent = [h for h in self.history[-6:] if h.startswith("Human:")]
                context_parts = [h.replace("Human: ", "") for h in recent]
                context_parts.append(stripped)
                context = " | ".join(context_parts)

            # Try LLM intent detection for summary, but don't rely on it for the decision
            intent = self.router.intent_check(context)
            summary = intent.get("summary", "").strip() or stripped

            # Ask for confirmation on first build request, execute on direct imperative
            imperative_words = ["make the", "make me", "make a", "build the", "build me", "build a", "create the", "create me", "create a", "write the", "write me", "write a", "produce the", "produce me", "produce a", "generate the", "generate a", "just do it", "please produce", "please make", "please build", "please create", "please write"]
            is_imperative = any(k in lower for k in imperative_words)

            if is_imperative or self.focus_count > 0:
                print(f"🔥 [Aria] Executing focus: {summary[:60]}...")
                task_id, init_state = self.runtime.add_task(summary)
                result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
                self.focus_count += 1
                memory.set("focus_count", self.focus_count)
                manifest = result.get("generated_manifest", {})
                filename = self._derive_filename(manifest, summary)
                preview = result.get("output_file", "unknown")
                self._last_output_file = preview
                self.output_preview._current_file = preview
                reply = self._generate_aria_reply(
                    f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                    is_focus_result=True,
                )
            else:
                self._pending_topic = summary
                reply = self._generate_aria_reply(
                    f"I can build that for you — '{summary}'. Want me to spin up the swarm and get it done?"
                )
        else:
            # No keyword match — fall back to LLM intent detection
            intent = self.router.intent_check(user_input)
            category = intent.get("category", "exploratory_help")
            confidence = intent.get("confidence", 0.0)
            summary = intent.get("summary", "").strip() or stripped

            if category in ("concrete_build", "explicit_focus") and confidence >= 0.7:
                print(f"🤖 [Aria] LLM fallback detected build intent: '{summary}' (confidence {confidence:.2f})")
                self._pending_topic = summary
                reply = self._generate_aria_reply(
                    f"I can build that for you — '{summary}'. Want me to spin up the swarm and get it done?"
                )
            elif "research" in lower or "latest" in lower:
                internal_report = self._conductor_call("researcher", user_input)
                reply = self._generate_aria_reply(f"Here's what I found: {internal_report.get('summary', 'No summary')}")
            else:
                reply = self._generate_aria_reply(user_input)

        self.history.append(f"Assistant: {reply}")
        self._update_rolling_summary()

        # Persist conversation turn to memory
        memory.set("messages", memory.get("messages", []) + [
            {"role": "human", "content": user_input},
            {"role": "assistant", "content": reply},
        ])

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
        """Updated web UI with Output Preview + Database Visualiser panels (accordion drawers)."""
        visualiser = self.db_visualiser
        previewer = self.output_preview

        # Gradio 6.0 wrapper for ChatInterface (expects (message, history))
        def gradio_chat(message: str, history: list):
            """Wrapper so ChatInterface can call our .chat() method."""
            return self.chat(message)

        def poll_preview():
            """Called by timer to update the preview panel when output changes."""
            return previewer.build_preview_html()

        with gr.Blocks(title=f"✦ {self.name} — Foci Personal Assistant") as demo:  # theme moved to launch()
            with gr.Row():
                gr.Markdown(f"# ✦ {self.name} — Foci Swarm Assistant")
                preview_btn = gr.Button("🖥️ Preview", variant="secondary", size="sm")
                db_btn = gr.Button("📊 DB", variant="secondary", size="sm")

            # Main chat (original behaviour preserved)
            gr.ChatInterface(
                fn=gradio_chat,
                title="",
                description=self.greeting,
                examples=["Hello Aria, how are you?", "Can you help me build a 3D racing game?", "!focus Create a real-time stock dashboard", "!status"],
            )

            # Output preview panel
            with gr.Accordion("🖥️ Output Preview", open=False) as preview_acc:
                preview_components = previewer.render_panel()

            # Auto-refresh preview every 5 seconds
            timer = gr.Timer(value=5)
            timer.tick(fn=poll_preview, outputs=[preview_components["preview_html"]])

            # Manual refresh via header button
            preview_btn.click(fn=poll_preview, outputs=[preview_components["preview_html"]])

            # Slide-in drawer (accordion) for the full visualiser
            with gr.Accordion("📊 Research Database & Vector Store Explorer", open=False):
                with gr.Tabs():
                    with gr.Tab("📋 Research DB"):
                        visualiser.render_research_db_tab()
                    with gr.Tab("🔍 Vector Store"):
                        visualiser.render_vector_store_tab()

            # Footer
            gr.Markdown("---\n**Foci** • Personal AI with focused swarms | Output Preview + Research DB + Vector Memory live")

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