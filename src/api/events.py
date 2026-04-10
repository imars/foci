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
    """Thread-safe event bus bridging sync pipeline execution to async SSE.

    Supports SSE reconnection: all emitted events are buffered in a list.
    Each iterate() call reads from its own cursor position in the buffer,
    so multiple/reconnecting SSE readers don't interfere with each other.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self._buffer: list[PipelineEvent] = []
        self._waiters: list[asyncio.Event] = []
        self._closed = False

    def emit(self, event: PipelineEvent) -> None:
        """Thread-safe emit — callable from the sync graph.invoke() thread."""
        self.loop.call_soon_threadsafe(self._emit_internal, event)

    def _emit_internal(self, event: PipelineEvent) -> None:
        """Must run on the event loop thread."""
        self._buffer.append(event)
        self._wake_all()

    def _wake_all(self) -> None:
        """Wake all waiting iterate() coroutines."""
        for w in self._waiters:
            w.set()

    def close(self) -> None:
        """Signal end of stream."""
        self._closed = True
        # Wake up all waiting readers
        self.loop.call_soon_threadsafe(self._wake_all)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def event_count(self) -> int:
        return len(self._buffer)

    async def iterate(self, from_cursor: int = 0) -> AsyncIterator[PipelineEvent]:
        """Async generator that yields events until the bus is closed.

        Each reader maintains its own cursor into the shared buffer,
        so SSE disconnect/reconnect works safely with no event loss.

        Args:
            from_cursor: start reading from this index in the buffer.
        """
        pos = from_cursor
        waiter = asyncio.Event()
        self._waiters.append(waiter)
        try:
            while True:
                # Yield any buffered events we haven't read yet
                while pos < len(self._buffer):
                    yield self._buffer[pos]
                    pos += 1

                # If closed after draining buffer, done
                if self._closed:
                    return

                # Wait for new events or close signal
                waiter.clear()
                await waiter.wait()
        finally:
            self._waiters.remove(waiter)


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
