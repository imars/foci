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
import time
import uuid
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from enum import Enum
import gradio as gr
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.runtime.pa_runtime import get_runtime
from src.memory.simple_memory import memory
from src.agents.assistant.hybrid_llm_router import get_hybrid_router
from src.agents.assistant.async_runtime import get_async_task_manager, TaskStatus
from src.runtime.llm_provider import LLMProvider
from src.observation import (
    EventType as _ObsEvent,
    Layer as _ObsLayer,
    call_context as _obs_call_context,
    prompt_shape_hash as _obs_prompt_shape_hash,
    record as _obs_record,
)
from src.api.loki_planner import LokiActionPlan, plan  # ← Loki planner integration
from .db_visualiser import DatabaseVisualiser  # ← Database Visualiser component
from .output_preview import OutputPreview      # ← Output Preview component

BOOTSTRAP_PATH = Path(__file__).parent / "assistant.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

class Assistant:
    def __init__(self, front_end: str = "web"):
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
        # Async task management
        self.async_manager = get_async_task_manager()
        self.pending_tasks = {}
        # L0 observation context: only captured when invoked from the
        # single-shot CLI front-end (loki <prompt> style). The web path
        # is Gold-mode / L1 territory; its observations are emitted by
        # the API runtime wrapper, not here.
        self._front_end = front_end
        self._obs_session_id = uuid.uuid4().hex[:8]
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
            print(f"📈 [Loki] Interactivity level now {self.interactivity_level}")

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

    # Static prompt shapes used by _generate_loki_reply. Hashed at
    # module scope so the same shape → same hash across processes; the
    # user's substituted `content` never enters the hash.
    _LOKI_REPLY_TEMPLATE = (
        "You are Loki. Reply warmly and concisely to: {content}"
    )
    _LOKI_FOCUS_RESULT_TEMPLATE = (
        "You are Loki. User just finished a focus. Result:\n{content}\n"
        "Reply warmly, proactively, in character (suggest next step)."
    )

    def _generate_loki_reply(self, content: str, is_focus_result: bool = False) -> str:
        remote_llm = self._llm_provider.get_llm(remote=True)
        if is_focus_result:
            template = self._LOKI_FOCUS_RESULT_TEMPLATE
        else:
            template = self._LOKI_REPLY_TEMPLATE
        prompt = template.format(content=content)
        t0 = time.monotonic()
        reply_text: Optional[str] = None
        error_type: Optional[str] = None
        try:
            with _obs_call_context(
                caller="main_chat",
                session_id=getattr(self, "_obs_session_id", None),
            ):
                reply = remote_llm.invoke(prompt)
            reply_text = reply.content.strip()
            return reply_text
        except Exception as e:
            error_type = type(e).__name__
            print(f"⚠️ [Loki] Reply generation failed: {error_type} — returning raw content")
            return content
        finally:
            # L0 observation — only capture for the single-shot CLI path.
            # Web chat already goes through L1 via the API runtime wrapper.
            if self._front_end == "cli":
                latency_ms = int((time.monotonic() - t0) * 1000)
                _obs_record(
                    _ObsLayer.L0, _ObsEvent.CLI_COMPLETION,
                    session_id=self._obs_session_id,
                    payload={
                        "model": getattr(self, "remote_model", None),
                        "prompt_shape_hash": _obs_prompt_shape_hash(template),
                        "completion_length": (
                            len(reply_text) if reply_text is not None else 0
                        ),
                        # user-accepted is not observable in a REPL loop;
                        # reserved for a future single-shot `loki <prompt>`
                        # invocation where exit-status can carry intent.
                        "user_accepted": None,
                        "latency_ms": latency_ms,
                        # cost — the provider doesn't expose per-call
                        # cost accounting here; leave null for M0.
                        "cost": None,
                        "is_focus_result": bool(is_focus_result),
                        "error_type": error_type,
                    },
                )

    def _conductor_call(self, agent: str, task: str):
        """Loki internally commands any agent (Researcher, Architect, Coder, etc.)."""
        print(f"🎼 [Loki Conductor] Calling {agent} for: {task[:80]}...")
        if agent == "researcher":
            from src.agents.researcher import ResearcherAgent
            researcher = ResearcherAgent({}, None, self._llm_provider.get_llm(remote=False))
            return researcher.research(task)
        elif agent == "architect":
            from src.agents.architect import ArchitectAgent
            architect = ArchitectAgent({}, None, self._llm_provider.get_llm(remote=False), mode="pa")
            return architect.process(task, command="upscale")
        return {"summary": "Conductor call complete"}

    def chat(self, user_input: str) -> str:
        self.history.append(f"Human: {user_input}")
        self._update_interactivity_level()

        # ── EXPLICIT COMMANDS ─────────────────────
        stripped = user_input.strip()
        if stripped.startswith(self.command_prefix + " "):
            instructions = stripped[len(self.command_prefix) + 1 :].strip()
            print(f"🚀 [Loki] Running full focus: {instructions[:60]}...")
            task_id, init_state = self.runtime.add_task(instructions)
            result = self.runtime.run(init_state, max_steps=self.max_steps_focus)
            self.focus_count += 1
            memory.set("focus_count", self.focus_count)
            manifest = result.get("generated_manifest", {})
            filename = self._derive_filename(manifest, instructions)
            preview = result.get("output_file", "unknown")
            self._last_output_file = preview
            self.output_preview._current_file = preview
            reply = self._generate_loki_reply(
                f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                is_focus_result=True,
            )
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped == self.status_command:
            print("📊 [Loki] Quick status check...")
            status_msg = self._llm_provider.get_llm(remote=True).invoke(
                "Return current git status and list of files in out/ (safe read-only)."
            ).content
            reply = self._generate_loki_reply(f"Status:\n{status_msg}")
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        # ── ASYNC TASK STATUS COMMANDS ─────────────────────
        if stripped == "!status":
            print("📊 [Async] Checking task status...")
            reply = self.check_task_status()
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped == "!tasks":
            print("📋 [Async] Listing all tasks...")
            reply = self.check_task_status()  # List all tasks when no ID specified
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped.startswith("!status "):
            task_id = stripped[8:].strip()
            print(f"📊 [Async] Checking status of task {task_id[:8]}...")
            reply = self.check_task_status(task_id)
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        if stripped.startswith("!cancel "):
            task_id = stripped[8:].strip()
            print(f"🚫 [Async] Cancelling task {task_id[:8]}...")
            success = self.async_manager.cancel_task(task_id)
            if success:
                reply = f"✅ Task {task_id[:8]}... cancelled successfully."
            else:
                reply = f"❌ Failed to cancel task {task_id[:8]}... (not found or already completed)"
            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        # ── SYSTEM REPORT COMMANDS ─────────────────────
        if stripped == "!system" or ("system" in stripped.lower() and "report" in stripped.lower()):
            print("📊 [Analyst] Generating system report...")
            try:
                from src.agents.analyst import AnalystAgent
                from src.runtime.llm_provider import get_hybrid_router

                analyst = AnalystAgent(
                    signal_bus=self.signal_bus,
                    llm=get_hybrid_router().provider.get_llm()
                )
                report = analyst.analyze(query=stripped, scope="full")
                reply = f"### 📊 System Analysis Report\n\n{report}"
            except Exception as e:
                print(f"❌ [Analyst] Error generating report: {e}")
                reply = f"❌ Failed to generate system report: {str(e)}"

            self.history.append(f"Assistant: {reply}")
            self._update_rolling_summary()
            return reply

        # ── PENDING PLAN CONFIRMATION ─────────────────────
        confirm_keywords = ["yes", "yeah", "yep", "sure", "do it", "go ahead", "let's go", "please", "ok", "okay", "go for it"]
        lower = stripped.lower()
        is_confirmation = lower in confirm_keywords or any(lower.startswith(k) for k in confirm_keywords)
        pending_topic = getattr(self, "_pending_topic", None)

        if pending_topic and is_confirmation:
            task_description = pending_topic
            print(f"🚀 [Loki] Running agreed plan: {task_description[:80]}...")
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
            reply = self._generate_loki_reply(
                f"Focus complete. File: {filename}\nPreview: {preview}\nSuccess: {result.get('success')}",
                is_focus_result=True,
            )
        # ── LOKI PLANNER INTEGRATION (Proactivity Level 1) ─────────────────────
        elif self.proactivity >= 1:
            # Convert history to planner format (last 6 turns)
            planner_history = []
            for item in self.history[-12:]:  # Last 6 turns (2 messages per turn)
                if item.startswith("Human: "):
                    planner_history.append({"role": "human", "content": item[7:]})
                elif item.startswith("Assistant: "):
                    planner_history.append({"role": "assistant", "content": item[12:]})

            # Call Loki planner to analyze intent and decide on actions
            llm = self._llm_provider.get_llm(remote=True)
            try:
                action_plan = plan(
                    user_prompt=user_input,
                    conversation_history=planner_history,
                    notes=[],
                    deferred=[],
                    proactivity=self.proactivity,
                    llm=llm,
                    last_result=None
                )

                if action_plan.run_pipeline and len(action_plan.actions) > 0:
                    # This is a task that needs the full pipeline
                    print(f"🚀 [Loki Proactive] Running pipeline for: {user_input[:60]}...")
                    reply = action_plan.reply
                    # Launch the pipeline in background (simplified for now)
                    self._launch_pipeline_from_plan(action_plan, user_input)
                else:
                    # Simple conversation - just use the planner's reply
                    reply = action_plan.reply

            except Exception as e:
                print(f"⚠️ [Loki Planner Error] {e}")
                # Fallback to simple conversation
                reply = self._generate_loki_reply(user_input)

        self.history.append(f"Assistant: {reply}")
        self._update_rolling_summary()

        # Persist conversation turn to memory
        memory.set("messages", memory.get("messages", []) + [
            {"role": "human", "content": user_input},
            {"role": "assistant", "content": reply},
        ])

        return reply

    def _launch_pipeline_from_plan(self, action_plan, user_input):
        """Launch the Foci pipeline based on Loki's action plan asynchronously."""
        # Submit async task for background execution
        task_id = self.async_manager.submit_task(
            user_input=user_input,
            action_plan=action_plan,
            callback=lambda task: self._on_task_completion(task, user_input)
        )

        # Store task reference
        self.pending_tasks[task_id] = {
            'user_input': user_input,
            'submitted_at': time.time()
        }

        # Return immediate acknowledgment
        return f"🚀 Pipeline launched! Task ID: {task_id[:8]}... " \
               f"I'll notify you when it's complete. " \
               f"You can continue chatting or check status with `!status`."

    def _on_task_completion(self, task: Any, user_input: str):
        """Callback for when async task completes."""
        if task.status == TaskStatus.COMPLETED:
            self.focus_count += 1
            memory.set("focus_count", self.focus_count)
            manifest = task.result.get("generated_manifest", {})
            filename = self._derive_filename(manifest, user_input)
            preview = task.result.get("output_file", "unknown")
            self._last_output_file = preview
            self.output_preview._current_file = preview

            print(f"✅ [Async] Task {task.task_id[:8]}... completed: {filename}")

            # Notify user in next interaction
            if hasattr(self, '_completion_notifications'):
                self._completion_notifications[task.task_id] = {
                    'message': f"✅ Task completed! Result: {filename}",
                    'filename': filename,
                    'preview': preview
                }
        else:
            print(f"❌ [Async] Task {task.task_id[:8]}... failed: {task.error}")

    def check_task_status(self, task_id: str = None) -> str:
        """Check status of async tasks."""
        if task_id:
            task = self.async_manager.get_task_status(task_id)
            if not task:
                return f"❌ Task {task_id} not found."

            status_emoji = {
                TaskStatus.PENDING: "⏳",
                TaskStatus.RUNNING: "🔄",
                TaskStatus.COMPLETED: "✅",
                TaskStatus.FAILED: "❌"
            }

            emoji = status_emoji.get(task.status, "⚠️")
            progress = int(task.progress * 100) if task.progress else 0

            if task.status == TaskStatus.COMPLETED:
                filename = task.result.get('generated_manifest', {}).get('codename', 'output')
                return f"{emoji} Task {task_id[:8]}... COMPLETED ({progress}%)\n" \
                       f"📄 Result: {filename}\n" \
                       f"👁️ Preview: {task.result.get('output_file', 'unknown')}"
            elif task.status == TaskStatus.FAILED:
                return f"{emoji} Task {task_id[:8]}... FAILED\n" \
                       f"💥 Error: {task.error}"
            else:
                duration = int(time.time() - task.created_at)
                return f"{emoji} Task {task_id[:8]}... {task.status.value.upper()} " \
                       f"({progress}%) - Running for {duration}s"
        else:
            # List all tasks
            tasks = self.async_manager.list_tasks()
            if not tasks:
                return "📋 No active or recent tasks."

            status_lines = ["### Active/Recent Tasks:"]
            for task in sorted(tasks, key=lambda t: t.updated_at, reverse=True):
                status_emoji = {
                    TaskStatus.PENDING: "⏳",
                    TaskStatus.RUNNING: "🔄",
                    TaskStatus.COMPLETED: "✅",
                    TaskStatus.FAILED: "❌"
                }
                emoji = status_emoji.get(task.status, "⚠️")
                status_lines.append(
                    f"{emoji} {task.task_id[:8]}... {task.status.value.upper()} " \
                    f"- {task.user_input[:50]}..."
                )
            return "\n".join(status_lines)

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
                examples=["Hello Loki, how are you?", "Can you help me build a 3D racing game?", "!focus Build a CLI task manager", "!status"],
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
    assistant = Assistant(front_end=mode)
    if mode == "cli":
        assistant.cli_loop()
    else:
        assistant.launch_web()