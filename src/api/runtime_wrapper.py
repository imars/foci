"""EventEmittingRuntime — wraps PARuntime nodes with SSE event emission + Loki orchestration."""
import asyncio
import hashlib
import time
from typing import Dict, Any, Optional

from src.runtime.pa_runtime import PARuntime
from src.api.events import PipelineEvent, TaskEventBus, create_bus, remove_bus, _buses
from src.api.loki_planner import plan as loki_plan, LokiActionPlan


class EventEmittingRuntime(PARuntime):
    """PARuntime subclass that emits pipeline events for SSE streaming.

    Loki orchestrates all prompts: decides whether to chat, dispatch agents,
    or run the full pipeline. The !focus escape hatch bypasses Loki and
    dispatches the pipeline directly.
    """

    def __init__(self, mode: str = "pa"):
        super().__init__(mode=mode)
        self._current_bus: TaskEventBus | None = None
        self._current_task_id: str | None = None
        self._cancelled: bool = False
        self._active_tasks: dict[str, TaskEventBus] = {}
        self._proactivity: int = 1  # 0=reactive, 1=suggestive, 2=active

    @property
    def proactivity(self) -> int:
        return self._proactivity

    @proactivity.setter
    def proactivity(self, value: int) -> None:
        self._proactivity = max(0, min(2, value))

    def cancel(self, task_id: Optional[str] = None) -> None:
        """Signal a running pipeline to stop at the next node transition."""
        self._cancelled = True

    def _check_cancelled(self, state: Dict[str, Any]) -> bool:
        if self._cancelled:
            self._emit("error", agent="system", content="Pipeline cancelled by user.")
            state["next_role"] = "END"
            return True
        return False

    def _emit(self, event_type: str, agent: str = "", content: str = "", **metadata) -> None:
        if self._current_bus:
            self._current_bus.emit(PipelineEvent(
                event_type=event_type,
                agent=agent,
                content=content,
                timestamp=time.time(),
                metadata=metadata,
            ))

    # === Node overrides — emit events around parent calls ===

    def planner_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="planner")
        result = super().planner_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="planner",
                   content=getattr(msg, "content", str(msg)),
                   next_role=result.get("next_role", ""))
        return result

    def researcher_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="researcher")
        result = super().researcher_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="researcher",
                   content=getattr(msg, "content", str(msg)))
        return result

    def architect_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="architect")
        result = super().architect_node(state)
        msg = result.get("messages", [{}])[-1]
        steps = result.get("build_steps", [])
        self._emit("agent_message", agent="architect",
                   content=getattr(msg, "content", str(msg)),
                   build_steps=len(steps))
        return result

    def coder_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END", "output_version": state.get("output_version", 0)}
        self._emit("agent_start", agent="coder",
                   step_index=state.get("current_step_index"),
                   step_total=len(state.get("build_steps") or []))
        prev_version = state.get("output_version", 0)
        result = super().coder_node(state)
        msg = result.get("messages", [{}])[-1]
        new_version = result.get("output_version", prev_version)
        self._emit("agent_message", agent="coder",
                   content=getattr(msg, "content", str(msg)))
        if new_version > prev_version:
            self._emit("output_written", agent="coder",
                       content=state.get("target_filename", ""),
                       version=new_version,
                       task_slug=state.get("task_slug", ""),
                       filename=state.get("target_filename", ""))
        return result

    def tester_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="tester",
                   attempt=state.get("tester_attempts", 0) + 1)
        result = super().tester_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="tester",
                   content=getattr(msg, "content", str(msg)),
                   success=result.get("success", False),
                   next_role=result.get("next_role", ""))
        return result

    def executor_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="executor")
        result = super().executor_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="executor",
                   content=getattr(msg, "content", str(msg)),
                   success=result.get("success", False))
        return result

    # === Agent dispatch (standalone, outside full pipeline) ===

    def _execute_action(self, agent_name: str, task: str) -> str:
        """Dispatch a single agent and return its result as text."""
        from src.runtime.llm_provider import LLMProvider
        provider = LLMProvider()

        if agent_name == "researcher":
            report = self.researcher.research(task, task_id="loki", task_slug="loki")
            return report.get("summary", str(report))
        elif agent_name == "architect":
            result = self.architect.process(task, command="upscale")
            focuses = result.get("generated_focuses", [])
            if focuses:
                return str(focuses[0])[:2000]
            return str(result.get("decomposition_tree", "No manifest generated"))[:2000]
        else:
            return f"Agent '{agent_name}' requires the full pipeline. Use !focus to build."

    # === Memory helpers ===

    def _get_memory(self):
        from src.memory.simple_memory import memory
        return memory

    def _load_context(self):
        mem = self._get_memory()
        return (
            mem.get("loki_history", [])[-12:],  # Last 6 turns (Loki-only)
            mem.get("loki_notes", []),
            mem.get("loki_deferred", []),
            mem.get("loki_last_result", None),
        )

    def _save_context(self, plan: LokiActionPlan, user_prompt: str, reply: str,
                      last_result: Optional[str] = None) -> None:
        mem = self._get_memory()
        # Save conversation turn to Loki's own history (separate from pipeline messages)
        history = mem.get("loki_history", [])
        history.extend([
            {"role": "human", "content": user_prompt},
            {"role": "assistant", "content": reply},
        ])
        mem.set("loki_history", history[-100:])

        # Save notes
        if plan.notes:
            notes = mem.get("loki_notes", [])
            notes.extend(plan.notes)
            mem.set("loki_notes", notes[-50:])

        # Save deferred actions
        if plan.defer:
            deferred = mem.get("loki_deferred", [])
            deferred.extend(plan.defer)
            mem.set("loki_deferred", deferred[-20:])

        # Save last result for context
        if last_result:
            mem.set("loki_last_result", last_result[:1000])

    # === Query resolution ===

    # Short confirmation phrases that don't describe a task themselves.
    _CONFIRMATION_WORDS = {
        "go ahead", "yes", "do it", "please go ahead", "proceed", "start",
        "begin", "continue", "let's do it", "let's go", "make it so",
        "build it", "sure", "ok", "okay", "yep", "go for it", "ship it",
        "sounds good", "let's build it", "please", "please do",
        "you decide", "your choice", "whatever you think",
    }

    def _resolve_pipeline_query(self, current_msg: str,
                                 conversation_history: list[dict]) -> str:
        """If *current_msg* is just a confirmation, walk the conversation
        history backwards to find the substantive user request that the
        pipeline should actually build."""
        normalised = current_msg.strip().rstrip(".!").lower()
        # If the message has real substance (long enough or not a known
        # confirmation), use it as-is.
        if normalised not in self._CONFIRMATION_WORDS and len(normalised) > 30:
            return current_msg

        # Walk history backwards looking for the last substantive human message.
        for msg in reversed(conversation_history):
            if msg.get("role") != "human":
                continue
            candidate = msg.get("content", "").strip()
            candidate_norm = candidate.rstrip(".!").lower()
            if candidate_norm in self._CONFIRMATION_WORDS:
                continue  # skip earlier confirmations too
            if len(candidate) > 15:
                return candidate

        # Fallback: nothing better found, use original.
        return current_msg

    # === Task lifecycle ===

    def _make_task_id(self, user_query: str) -> str:
        return hashlib.md5(f"{user_query}{time.time()}".encode()).hexdigest()[:12]

    def _setup_bus(self, task_id: str) -> TaskEventBus:
        """Create and register a bus for a task."""
        bus = create_bus("pending")
        remove_bus("pending")
        _buses[task_id] = bus
        self._current_bus = bus
        self._current_task_id = task_id
        self._active_tasks[task_id] = bus
        return bus

    def _teardown_bus(self, task_id: str, bus: TaskEventBus) -> None:
        bus.close()
        self._active_tasks.pop(task_id, None)
        if self._current_task_id == task_id:
            self._current_bus = None
            self._current_task_id = None

    def _record_task(self, task_id: str, prompt: str, status: str,
                     agents: str, start_time: float) -> None:
        """Append a completed task summary to memory for dashboard history."""
        mem = self._get_memory()
        history = mem.get("task_history", [])
        elapsed = time.time() - start_time
        hours, remainder = divmod(int(elapsed), 3600)
        mins, secs = divmod(remainder, 60)
        history.append({
            "id": task_id[:8],
            "prompt": prompt[:120],
            "status": status,
            "agents": agents,
            "time": f"{hours:02d}:{mins:02d}:{secs:02d}",
            "timestamp": time.time(),
        })
        mem.set("task_history", history[-200:])

    async def run_task(self, user_query: str) -> str:
        """Loki-orchestrated task execution. Returns task_id."""
        self._cancelled = False
        stripped = user_query.strip()

        # ── !focus escape hatch: bypass Loki, run full pipeline ──
        if stripped.startswith("!focus "):
            return await self._run_pipeline(stripped[len("!focus "):].strip())

        # ── Loki orchestration ──
        task_id = self._make_task_id(user_query)
        bus = self._setup_bus(task_id)

        task_start = time.time()
        agents_used = ["loki"]

        try:
            self._emit("agent_start", agent="loki", content="Loki is thinking...")

            # Build context and plan
            history, notes, deferred, last_result = self._load_context()
            from src.runtime.llm_provider import LLMProvider
            llm = LLMProvider().get_llm(remote=True)
            action_plan = await asyncio.to_thread(
                loki_plan, stripped, history, notes, deferred,
                self._proactivity, llm, last_result,
            )

            # Apply proactivity change if requested
            if action_plan.set_proactivity is not None:
                self.proactivity = action_plan.set_proactivity
                self._emit("agent_message", agent="loki",
                           content=f"Proactivity set to {self._proactivity}",
                           proactivity=self._proactivity)

            # Emit Loki's reply immediately
            self._emit("agent_message", agent="loki", content=action_plan.reply)

            # Execute actions (if any)
            last_action_result = None

            # Pipeline decision is LLM-driven — trust Loki's run_pipeline flag.
            # Detect obvious build requests the LLM missed:
            #   - At proactivity 2: any build keyword triggers pipeline
            #   - At proactivity 1: confirmation + build keyword triggers pipeline
            #     (e.g. "go ahead and build the app" contains both)
            _build_keywords = ("build", "create", "produce", "make", "implement",
                               "generate", "write", "develop", "code")
            _lower = stripped.lower()
            _has_build_kw = any(kw in _lower for kw in _build_keywords)
            _has_confirmation = any(kw in _lower for kw in self._CONFIRMATION_WORDS)
            proactive_override = (
                not action_plan.run_pipeline
                and _has_build_kw
                and (self._proactivity >= 2 or (self._proactivity >= 1 and _has_confirmation))
            )
            if proactive_override:
                print(f"⬆️ [Loki] Proactivity override: detected build request → run_pipeline=true")

            needs_pipeline = (
                action_plan.run_pipeline
                or proactive_override
                or any(a.get("agent") in ("architect", "coder", "tester", "executor") for a in action_plan.actions)
            )

            if needs_pipeline:
                # Resolve the actual task: if the current message is just a
                # confirmation ("go ahead", "yes", etc.), the real task is in
                # the conversation history — use it instead.
                pipeline_query = self._resolve_pipeline_query(stripped, history)
                # Save context before delegating to pipeline
                self._save_context(action_plan, stripped, action_plan.reply)

                # Detect model preference — LLM extraction + keyword fallback
                model_pref = action_plan.model_preference
                if not model_pref:
                    _lower = stripped.lower()
                    if any(kw in _lower for kw in ("local llm", "local model", "run locally", "use local", "offline")):
                        model_pref = "local"
                    elif any(kw in _lower for kw in ("cloud model", "use cloud", "remote model")):
                        model_pref = "cloud"

                # Detect coding mode — LLM extraction + keyword fallback
                coding_mode = action_plan.coding_mode
                if not coding_mode:
                    _lower = stripped.lower() if not model_pref else _lower
                    if any(kw in _lower for kw in ("diff cod", "diff-based", "diff mode", "snippet mode")):
                        coding_mode = "diff"
                    elif any(kw in _lower for kw in ("full file", "full-file", "regenerate full")):
                        coding_mode = "full"

                await self._run_pipeline_on_bus(
                    pipeline_query, task_id, bus,
                    model_preference=model_pref,
                    coding_mode=coding_mode,
                )
                self._record_task(task_id, pipeline_query, "complete",
                                  "loki \u2192 pipeline", task_start)
                return task_id

            for action in action_plan.actions:
                agent_name = action.get("agent", "")
                agent_task = action.get("task", stripped)
                agents_used.append(agent_name)

                self._emit("agent_start", agent=agent_name,
                           content=f"{agent_name.title()} working on: {agent_task[:80]}...")
                try:
                    result = await asyncio.to_thread(
                        self._execute_action, agent_name, agent_task)
                    self._emit("agent_message", agent=agent_name, content=result)
                    last_action_result = result
                except Exception as e:
                    self._emit("error", agent=agent_name, content=str(e))

            # Save context
            self._save_context(action_plan, stripped, action_plan.reply, last_action_result)

            self._emit("task_complete", agent="system",
                       content=action_plan.reply,
                       success=True, task_id=task_id)
            self._record_task(task_id, stripped, "complete",
                              " \u2192 ".join(agents_used), task_start)
        except Exception as e:
            self._emit("error", agent="system", content=str(e))
            self._record_task(task_id, stripped, "failed",
                              " \u2192 ".join(agents_used), task_start)
        finally:
            self._teardown_bus(task_id, bus)

        return task_id

    async def _run_pipeline(self, query: str) -> str:
        """Run the full LangGraph pipeline with its own bus (for !focus)."""
        task_id, init_state = self.add_task(query)
        bus = self._setup_bus(task_id)

        self._emit("agent_start", agent="system",
                   content=f"Task {task_id} started: {query[:100]}")

        try:
            result = await asyncio.to_thread(self.run, init_state)
            self._emit("task_complete", agent="system",
                       content=result.get("output_file", ""),
                       success=result.get("success", False),
                       task_id=task_id)
            self._save_pipeline_result(result)
        except Exception as e:
            self._emit("error", agent="system", content=str(e))
        finally:
            self._teardown_bus(task_id, bus)

        return task_id

    async def _run_pipeline_on_bus(self, query: str, task_id: str,
                                   bus: TaskEventBus,
                                   model_preference: str = None,
                                   coding_mode: str = None) -> None:
        """Run the full pipeline reusing an existing bus (for Loki delegation)."""
        _, init_state = self.add_task(query)
        if model_preference:
            init_state["model_preference"] = model_preference
            self.memory.set("task_model_preference", model_preference)
            print(f"🎯 [Pipeline] Model preference: {model_preference}")
        if coding_mode:
            init_state["coding_mode"] = coding_mode
            self.memory.set("task_coding_mode", coding_mode)
            print(f"🎯 [Pipeline] Coding mode: {coding_mode}")
        # Keep using the existing bus — don't create a new one
        self._current_bus = bus
        self._current_task_id = task_id

        self._emit("agent_start", agent="system",
                   content=f"Pipeline started: {query[:100]}")

        try:
            result = await asyncio.to_thread(self.run, init_state)
            self._emit("task_complete", agent="system",
                       content=result.get("output_file", ""),
                       success=result.get("success", False),
                       task_id=task_id)
            self._save_pipeline_result(result)
        except Exception as e:
            self._emit("error", agent="system", content=str(e))
        # Bus teardown is handled by the caller (run_task's finally block)

    def _save_pipeline_result(self, result: Dict[str, Any]) -> None:
        mem = self._get_memory()
        mem.set("loki_last_result",
                f"Pipeline completed: {result.get('output_file', 'unknown')}, "
                f"success={result.get('success', False)}")
