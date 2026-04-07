"""EventEmittingRuntime — wraps PARuntime nodes with SSE event emission."""
import asyncio
import time
from typing import Dict, Any

from src.runtime.pa_runtime import PARuntime
from src.api.events import PipelineEvent, TaskEventBus, create_bus, remove_bus


class EventEmittingRuntime(PARuntime):
    """PARuntime subclass that emits pipeline events for SSE streaming."""

    def __init__(self, mode: str = "pa"):
        super().__init__(mode=mode)
        self._current_bus: TaskEventBus | None = None
        self._current_task_id: str | None = None
        self._cancelled: bool = False

    def cancel(self) -> None:
        """Signal the running pipeline to stop at the next node transition."""
        self._cancelled = True

    def _check_cancelled(self, state: Dict[str, Any]) -> bool:
        """If cancelled, emit event and force END. Returns True if cancelled."""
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

    # === Task lifecycle ===

    async def run_task(self, user_query: str) -> str:
        """Submit and run a task, emitting events throughout. Returns task_id."""
        self._cancelled = False
        bus = create_bus("pending")
        self._current_bus = bus

        task_id, init_state = self.add_task(user_query)
        # Re-key the bus under the real task_id
        remove_bus("pending")
        from src.api.events import _buses
        _buses[task_id] = bus
        self._current_task_id = task_id

        self._emit("agent_start", agent="system",
                   content=f"Task {task_id} started: {user_query[:100]}")

        try:
            result = await asyncio.to_thread(self.run, init_state)
            self._emit("task_complete", agent="system",
                       content=result.get("output_file", ""),
                       success=result.get("success", False),
                       task_id=task_id)
        except Exception as e:
            self._emit("error", agent="system", content=str(e))
        finally:
            bus.close()
            self._current_bus = None
            self._current_task_id = None

        return task_id
