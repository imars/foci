"""Event bus for streaming pipeline events from sync LangGraph to async SSE."""
import asyncio
import time
from dataclasses import dataclass, field, asdict
from typing import AsyncIterator, Optional
import json


@dataclass
class PipelineEvent:
    event_type: str  # agent_start, agent_message, output_written, task_complete, error
    agent: str = ""
    content: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def to_sse(self) -> str:
        data = json.dumps(asdict(self), ensure_ascii=False)
        return f"data: {data}\n\n"


# Sentinel event signals end of stream
_SENTINEL = PipelineEvent(event_type="_sentinel")


class TaskEventBus:
    """Thread-safe event bus bridging sync pipeline execution to async SSE."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queue: asyncio.Queue[PipelineEvent] = asyncio.Queue()

    def emit(self, event: PipelineEvent) -> None:
        """Thread-safe emit — callable from the sync graph.invoke() thread."""
        self.loop.call_soon_threadsafe(self.queue.put_nowait, event)

    def close(self) -> None:
        """Signal end of stream."""
        self.emit(_SENTINEL)

    async def iterate(self) -> AsyncIterator[PipelineEvent]:
        """Async generator that yields events until sentinel."""
        while True:
            event = await self.queue.get()
            if event.event_type == "_sentinel":
                break
            yield event


# Module-level registry: task_id → bus
_buses: dict[str, TaskEventBus] = {}


def create_bus(task_id: str) -> TaskEventBus:
    loop = asyncio.get_running_loop()
    bus = TaskEventBus(loop)
    _buses[task_id] = bus
    return bus


def get_bus(task_id: str) -> Optional[TaskEventBus]:
    return _buses.get(task_id)


def remove_bus(task_id: str) -> None:
    _buses.pop(task_id, None)
