"""Tests for the A2A server wrapping a Foci DeveloperAgent.

Coverage:
- Agent card shape: name, version, skills, capability flags, URL.
- Executor: first-turn allocation reuses A2A task.id as foci Session.id;
  resume turns route the prompt to the same Session.
- Executor failure modes: BackendCalledProcessError → FAILED status;
  unknown-session resume → FAILED status with clear message.
- HTTP integration: spin the Starlette app under httpx ASGITransport,
  GET the well-known agent card, assert structure.

We never spawn a real CLI — `DeveloperAgent.send` is patched to a
stub that records calls and returns canned text.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import patch

import httpx
import pytest

from a2a.server.events import EventQueue
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.helpers import new_text_message
from a2a.types.a2a_pb2 import (
    Message,
    Part,
    Role,
    SendMessageRequest,
    Task as A2ATask,
    TaskState,
)

from src.agents.developer import (
    BackendCalledProcessError,
    BackendCancelledError,
    Chunk,
    DeveloperAgent,
)
from src.runtime.developer_a2a_server import (
    A2A_AGENT_VERSION,
    BEARER_SCHEME_NAME,
    OAUTH2_SCHEME_NAME,
    OIDC_SCHEME_NAME,
    DeveloperAgentExecutor,
    build_app,
    main as a2a_main,
    make_agent_card,
)
from src.runtime.developer_a2a_skills import DEFAULT_SKILLS


# ── helpers ─────────────────────────────────────────────────────────────────


def _developer_in(tmp_path: Path) -> DeveloperAgent:
    return DeveloperAgent(data_dir=tmp_path / "data" / "developer-a2a")


def _user_message(text: str, *, task_id: str = "", context_id: str = "") -> Message:
    """Build an A2A user Message with a single text Part. Empty
    task/context ids omit the field — protobuf treats "" as
    unset for string fields, which matches what the client sends
    on a first turn."""
    msg = new_text_message(text, role=Role.ROLE_USER)
    if task_id:
        msg.task_id = task_id
    if context_id:
        msg.context_id = context_id
    return msg


def _make_ctx(
    msg: Message,
    *,
    task_id: str,
    context_id: str,
    current_task: A2ATask | None = None,
) -> RequestContext:
    """Build a RequestContext the way the SDK's request handler does
    internally: a ServerCallContext, a SendMessageRequest wrapping
    the user message, and the resolved task_id / context_id /
    optional resume task. Centralised here so tests stay terse."""
    return RequestContext(
        call_context=ServerCallContext(),
        request=SendMessageRequest(message=msg),
        task_id=task_id,
        context_id=context_id,
        task=current_task,
    )


async def _drain(queue: EventQueue) -> List[object]:
    """Drain every event off the queue, marking each task_done.

    Critical detail: `EventQueue.close()` calls `await queue.join()`,
    which blocks forever unless every enqueued event has been
    `task_done()`'d. The simplest pattern in tests is to consume
    everything first (with a short per-event timeout to avoid
    hanging on an empty queue), THEN close. We do exactly that
    here so the close path returns quickly.
    """
    events: List[object] = []
    while True:
        try:
            ev = await asyncio.wait_for(queue.dequeue_event(), timeout=0.2)
        except asyncio.TimeoutError:
            break
        events.append(ev)
        queue.task_done()
    return events


async def _execute_and_drain(executor, ctx) -> List[object]:
    """Run the executor against a fresh EventQueue and return the
    events it pushed. Handles drain + close ordering so individual
    tests don't have to.
    """
    queue = EventQueue()
    try:
        await executor.execute(ctx, queue)
        return await _drain(queue)
    finally:
        await queue.close()


def _patch_send_stream(dev, *, side_effect=None, return_value=None, chunks=None):
    """Phase 4 test adapter — patches `dev.send_stream` (async iterator)
    with a fake that mirrors the previous `dev.send` (sync string) shape.

    Why this exists: the executor moved from `await asyncio.to_thread(
    dev.send, sid, prompt)` to `async for chunk in dev.send_stream(sid,
    prompt)`. Tests that previously did `patch.object(dev, "send",
    side_effect=...)` need an async-generator equivalent. This helper
    keeps the diff mechanical.

    Three modes:
    - `side_effect=fn` — `fn(sid, prompt) -> str` runs once per call;
      the returned string becomes one Chunk. If `fn` raises, the
      exception propagates from the async generator (consumed by the
      executor's `async for`).
    - `return_value="ok"` — yields one Chunk with that text on every call.
    - `chunks=["a", "b"]` — yields N Chunks per call, exercising the
      multi-chunk executor path that Phase 4 wires up.

    Multiple modes raise; pass exactly one.
    """
    set_modes = sum(
        x is not None for x in (side_effect, return_value, chunks)
    )
    if set_modes != 1:
        raise ValueError(
            "_patch_send_stream takes exactly one of side_effect / "
            "return_value / chunks"
        )

    if side_effect is not None:
        async def fake_stream(sid, prompt):
            text = side_effect(sid, prompt)  # may raise
            yield Chunk(text=text)
    elif return_value is not None:
        async def fake_stream(sid, prompt):
            yield Chunk(text=return_value)
    else:
        # chunks is not None
        async def fake_stream(sid, prompt):
            for c in chunks:
                yield Chunk(text=c)

    return patch.object(dev, "send_stream", side_effect=fake_stream)


# ── agent card ──────────────────────────────────────────────────────────────


def test_agent_card_advertises_streaming_no_push_no_extended():
    card = make_agent_card("127.0.0.1", 10001)
    assert card.name == "Foci Developer"
    assert card.version == A2A_AGENT_VERSION
    assert card.capabilities.streaming is True
    assert card.capabilities.push_notifications is False
    assert card.capabilities.extended_agent_card is False
    assert card.default_input_modes == ["text/plain"]
    assert card.default_output_modes == ["text/plain"]


def test_agent_card_url_reflects_host_port():
    card = make_agent_card("0.0.0.0", 12345)
    assert len(card.supported_interfaces) == 1
    iface = card.supported_interfaces[0]
    assert iface.protocol_binding == "JSONRPC"
    assert iface.url == "http://0.0.0.0:12345/"


def test_agent_card_lists_default_skills():
    card = make_agent_card("127.0.0.1", 10001)
    skill_ids = [s.id for s in card.skills]
    assert skill_ids == [s.id for s in DEFAULT_SKILLS]
    # Catch-all listed first so generic clients land on the right
    # skill without parsing the list.
    assert skill_ids[0] == "develop"


# ── executor: first turn allocates a Session that mirrors the A2A task id ──


@pytest.mark.asyncio
async def test_executor_first_turn_allocates_session_keyed_by_context(tmp_path):
    dev = _developer_in(tmp_path)
    captured: List[tuple[str, str]] = []

    def fake_send(sid: str, prompt: str) -> str:
        captured.append((sid, prompt))
        return f"reply for {prompt!r}"

    with _patch_send_stream(dev, side_effect=fake_send):
        executor = DeveloperAgentExecutor(dev)

        task_id = "11111111-1111-1111-1111-111111111111"
        ctx_id = "task-slug-foo"
        msg = _user_message("hello world", task_id=task_id, context_id=ctx_id)
        ctx = _make_ctx(msg, task_id=task_id, context_id=ctx_id)
        events = await _execute_and_drain(executor, ctx)

    # First turn for a never-seen context_id ⇒ Session allocated with
    # `session_id=` seeded from the A2A task_id (the find_or_new
    # `session_id=` hint takes effect on the new_session path).
    sess = dev.get_session(task_id)
    assert sess.id == task_id
    assert sess.task_slug == ctx_id
    # The Developer's send was driven with the prompt body.
    assert captured == [(task_id, "hello world")]
    # Lifecycle on the wire: Task → WORKING status → artifact →
    # COMPLETED status. Each A2A Task wraps one Developer turn;
    # multi-turn happens by the client sending a fresh Task with the
    # same context_id (NOT the same task_id). We assert by event
    # type names so the test doesn't get tangled in protobuf
    # import-paths.
    type_names = [type(e).__name__ for e in events]
    assert type_names[0] == "Task"
    assert "TaskStatusUpdateEvent" in type_names
    assert "TaskArtifactUpdateEvent" in type_names
    # Phase 4 wire shape: N chunk artifact events (append=True,
    # last_chunk=False) followed by exactly one terminal frame
    # (append=True, last_chunk=True, empty parts). The fake_send patch
    # yields one Chunk per call, so this test sees N=1 chunk event +
    # 1 terminal frame = 2 total. Concatenating the text Parts of the
    # non-terminal events gives the full response.
    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    chunk_events = [e for e in artifact_events if not e.last_chunk]
    terminal_events = [e for e in artifact_events if e.last_chunk]
    assert len(terminal_events) == 1, (
        f"expected exactly one last_chunk=True terminal frame; "
        f"got {len(terminal_events)}"
    )
    assert terminal_events[0].artifact.parts == [], (
        "terminal frame should have empty parts (signals end-of-stream)"
    )
    streamed_text = "".join(
        ev.artifact.parts[0].text for ev in chunk_events
    )
    assert streamed_text == "reply for 'hello world'"
    # Final status is COMPLETED — terminal.
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_executor_second_turn_finds_existing_session_by_context_id(tmp_path):
    """The multi-turn pattern: each turn arrives as a fresh A2A Task
    (new task_id), but the same `context_id` resolves back to the
    same foci Session. Pre-seed a Session, then send a turn whose
    `context.task_id` is fresh while `context.context_id` matches
    the existing slug — `find_or_new` picks up the existing Session
    and routes the prompt to it."""
    dev = _developer_in(tmp_path)
    pre = dev.new_session(
        session_id="22222222-2222-2222-2222-222222222222",
        task_slug="ctx-bar",
    )
    captured: List[tuple[str, str]] = []

    def fake_send(sid, prompt):
        captured.append((sid, prompt))
        return "ok"

    with _patch_send_stream(dev, side_effect=fake_send):
        executor = DeveloperAgentExecutor(dev)
        # Fresh A2A task_id, same context_id as pre-allocated Session.
        new_a2a_task_id = "77777777-7777-7777-7777-777777777777"
        msg = _user_message(
            "follow-up", task_id=new_a2a_task_id, context_id="ctx-bar",
        )
        ctx = _make_ctx(msg, task_id=new_a2a_task_id, context_id="ctx-bar")
        events = await _execute_and_drain(executor, ctx)

    # Routed to the existing Session by context_id, NOT by task_id.
    # No new Session was allocated — the registry still holds one.
    assert captured == [(pre, "follow-up")]
    assert len(dev.list_sessions()) == 1
    # A fresh Task event IS emitted (each turn is its own A2A Task),
    # plus the status/artifact updates.
    type_names = [type(e).__name__ for e in events]
    assert type_names[0] == "Task"
    assert "TaskArtifactUpdateEvent" in type_names


# ── executor: failure modes surface as FAILED status ────────────────────────


@pytest.mark.asyncio
async def test_executor_backend_failure_marks_task_failed(tmp_path):
    dev = _developer_in(tmp_path)

    def boom(sid, prompt):
        raise BackendCalledProcessError(
            binary="claude",
            returncode=2,
            stderr="bad flag",
            stdout="",
            session_id=sid,
        )

    with _patch_send_stream(dev, side_effect=boom):
        executor = DeveloperAgentExecutor(dev)

        task_id = "33333333-3333-3333-3333-333333333333"
        msg = _user_message("hi", task_id=task_id, context_id="ctx-failure")
        ctx = _make_ctx(msg, task_id=task_id, context_id="ctx-failure")
        events = await _execute_and_drain(executor, ctx)

    # The session was still allocated on the foci side, which is
    # what lets an operator inspect the failed turn afterwards.
    sess = dev.get_session(task_id)
    assert sess.id == task_id
    # No artifact got emitted; the last status update reports FAILED
    # and carries the CLI's stderr tail. We pull the LAST status
    # update because the executor pushes WORKING first.
    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert artifact_events == []
    assert status_events
    final = status_events[-1]
    # TaskState.TASK_STATE_FAILED == 4 in the protobuf enum; assert
    # symbolically against the enum value to stay version-resilient.
    from a2a.types.a2a_pb2 import TaskState as _TS
    assert final.status.state == _TS.TASK_STATE_FAILED
    # The error tail makes it into the status message so callers
    # can show users why the turn failed.
    failure_text = final.status.message.parts[0].text
    assert "bad flag" in failure_text


@pytest.mark.asyncio
async def test_executor_fresh_context_allocates_new_session(tmp_path):
    """A turn arriving with a never-seen-before context_id allocates
    a brand-new foci Session via `find_or_new`. The new Session's id
    equals the SDK-allocated A2A task_id (passed through as the
    `session_id=` hint to `find_or_new`)."""
    dev = _developer_in(tmp_path)
    captured: List[tuple[str, str]] = []

    def fake_send(sid, prompt):
        captured.append((sid, prompt))
        return "ack"

    with _patch_send_stream(dev, side_effect=fake_send):
        executor = DeveloperAgentExecutor(dev)
        a2a_task_id = "55555555-5555-5555-5555-555555555555"
        msg = _user_message(
            "fresh start", task_id=a2a_task_id, context_id="ctx-fresh",
        )
        ctx = _make_ctx(msg, task_id=a2a_task_id, context_id="ctx-fresh")
        await _execute_and_drain(executor, ctx)

    assert len(dev.list_sessions()) == 1
    sess = dev.list_sessions()[0]
    # First turn for this context: Session.id seeded from the A2A
    # task_id (find_or_new's `session_id=` hint takes effect on the
    # new_session path; subsequent turns ignore it).
    assert sess.id == a2a_task_id
    assert sess.task_slug == "ctx-fresh"
    assert captured == [(a2a_task_id, "fresh start")]


@pytest.mark.asyncio
async def test_executor_default_cwd_propagates_to_session(tmp_path):
    """The operator-provided `default_cwd` (from `--cwd` on the
    click entrypoint) flows down into the foci Session's `cwd` so
    the spawned CLI subprocess runs in the right directory."""
    dev = _developer_in(tmp_path)

    with _patch_send_stream(dev, return_value="ok"):
        executor = DeveloperAgentExecutor(dev, default_cwd="/srv/work")
        a2a_task_id = "66666666-6666-6666-6666-666666666666"
        msg = _user_message(
            "in-cwd", task_id=a2a_task_id, context_id="ctx-cwd",
        )
        ctx = _make_ctx(msg, task_id=a2a_task_id, context_id="ctx-cwd")
        await _execute_and_drain(executor, ctx)

    sess = dev.list_sessions()[0]
    assert sess.cwd == "/srv/work"


@pytest.mark.asyncio
async def test_executor_default_cwd_none_means_inherit(tmp_path):
    """`default_cwd=None` (the default) leaves Session.cwd unset, so
    the spawned CLI inherits this process's cwd — matching the
    pre-flag behaviour."""
    dev = _developer_in(tmp_path)

    with _patch_send_stream(dev, return_value="ok"):
        executor = DeveloperAgentExecutor(dev)  # default_cwd=None
        a2a_task_id = "77777777-7777-7777-7777-777777777777"
        msg = _user_message(
            "no-cwd", task_id=a2a_task_id, context_id="ctx-nocwd",
        )
        ctx = _make_ctx(msg, task_id=a2a_task_id, context_id="ctx-nocwd")
        await _execute_and_drain(executor, ctx)

    sess = dev.list_sessions()[0]
    assert sess.cwd is None


# ── guards: empty-context aliasing, whitespace prompts, concurrent send ────


def test_find_or_new_empty_string_aliases_sessions(tmp_path):
    """Documenting the underlying behaviour: `find_or_new(task_slug='')`
    DOES match an existing session with `task_slug == ''`. This is
    why the executor must pass `task_slug = context.context_id or
    None` — see the next test for the executor's call-site guard."""
    dev = _developer_in(tmp_path)
    s1 = dev.find_or_new(task_slug="", session_id="11111111")
    s2 = dev.find_or_new(task_slug="", session_id="22222222")
    # Empty string aliases: second call returns the first session.
    assert s1 == s2 == "11111111"
    assert len(dev.list_sessions()) == 1


@pytest.mark.asyncio
async def test_executor_normalises_empty_context_to_none_at_call_site(tmp_path):
    """The executor's `task_slug=context.context_id or None`
    normalisation prevents the empty-string aliasing bug above
    even on paths that bypass the SDK's RequestContext-init
    normalisation (custom request_context_builder, hand-crafted
    JSON-RPC, …). We capture the kwargs `find_or_new` actually
    receives to prove the defensive code is in place."""
    dev = _developer_in(tmp_path)
    captured_calls: List[dict] = []

    real_find_or_new = dev.find_or_new

    def spy(task_slug=None, **kwargs):
        captured_calls.append({"task_slug": task_slug, **kwargs})
        return real_find_or_new(task_slug=task_slug, **kwargs)

    # Bypass RequestContext's empty-string-to-UUID normalisation
    # by patching `context.context_id` after construction (the
    # in-init builder runs only on first read, so we monkey-patch
    # the attribute instead).
    with patch.object(dev, "find_or_new", side_effect=spy), \
         _patch_send_stream(dev, return_value="ok"):
        executor = DeveloperAgentExecutor(dev)
        msg = _user_message("hi", task_id="dddddddd-dddd-dddd-dddd-dddddddddddd")
        ctx = _make_ctx(msg, task_id="dddddddd-dddd-dddd-dddd-dddddddddddd",
                        context_id="legit-ctx")
        # Force-overwrite the resolved context_id to empty string,
        # simulating a path where the SDK didn't normalise.
        object.__setattr__(ctx, "_context_id", "")
        await _execute_and_drain(executor, ctx)

    assert captured_calls, "find_or_new was never called"
    # The executor's `or None` normalisation kicks in: even though
    # context.context_id was empty, find_or_new received None.
    assert captured_calls[0]["task_slug"] is None


@pytest.mark.asyncio
async def test_executor_whitespace_prompt_marked_failed(tmp_path):
    """A whitespace-only prompt is rejected via FAILED status (not
    by raising), so the client gets a clean structured signal and
    no CLI subprocess is invoked."""
    dev = _developer_in(tmp_path)
    captured: List[tuple[str, str]] = []

    def fake_send(sid, prompt):
        captured.append((sid, prompt))
        return "should not run"

    with _patch_send_stream(dev, side_effect=fake_send):
        executor = DeveloperAgentExecutor(dev)
        msg = _user_message(
            "   \t\n  ", task_id="cccccccc-cccc-cccc-cccc-cccccccccccc",
            context_id="ctx-whitespace",
        )
        ctx = _make_ctx(
            msg, task_id="cccccccc-cccc-cccc-cccc-cccccccccccc",
            context_id="ctx-whitespace",
        )
        events = await _execute_and_drain(executor, ctx)

    # CLI was never invoked.
    assert captured == []
    # Final status is FAILED with a clear message.
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events
    final = status_events[-1]
    assert final.status.state == _TS.TASK_STATE_FAILED
    assert "non-empty" in final.status.message.parts[0].text


def test_developer_send_serialises_concurrent_turns_per_session(tmp_path):
    """The per-Session lock in `DeveloperAgent.send` serialises two
    concurrent threads that hit the same session id. Without it,
    `subprocess.run([claude, "--resume", session.id, ...])` would
    interleave from two threads and corrupt Claude's session-store
    JSONL. We verify the lock by giving `send` a stub that records
    the order of `entered → returned` events; with the lock, no
    overlap is possible (entered → returned → entered → returned).
    """
    import threading
    from src.agents.developer import DeveloperAgent

    dev = DeveloperAgent(data_dir=tmp_path)
    sid = dev.new_session(task_slug="concurrent")

    events: List[str] = []
    events_lock = threading.Lock()
    enter_evt = threading.Event()
    release_evt = threading.Event()

    # Replace the agent's `_run` so we don't actually spawn subprocess
    # but DO take observable time inside the lock-protected region.
    def fake_run(self, argv, stdin, *, cwd, session_id, env_extra=None):
        with events_lock:
            events.append(f"enter:{session_id}")
        # The first thread to arrive sets `enter_evt` and waits for
        # the second thread to TRY to enter. If the lock is broken,
        # the second thread will append "enter" before we release.
        if not enter_evt.is_set():
            enter_evt.set()
            release_evt.wait(timeout=2.0)
        with events_lock:
            events.append(f"exit:{session_id}")
        return "ok"

    # Bind the fake to this instance.
    import types
    dev._run = types.MethodType(fake_run, dev)

    def go():
        dev.send(sid, "ping")

    t1 = threading.Thread(target=go)
    t2 = threading.Thread(target=go)
    t1.start()
    # Wait for t1 to be inside the lock-protected section.
    enter_evt.wait(timeout=2.0)
    t2.start()
    # Give t2 a moment to TRY to enter (it should be blocked on the lock).
    import time as _time
    _time.sleep(0.1)
    # Now release t1 — it'll exit the section and t2 will enter.
    release_evt.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    # Without the lock: events would be [enter, enter, exit, exit].
    # With the lock: events are [enter, exit, enter, exit] — strict
    # alternation per (enter, exit) pair for the same session.
    assert events == [
        f"enter:{sid}",
        f"exit:{sid}",
        f"enter:{sid}",
        f"exit:{sid}",
    ], f"concurrent sends overlapped: {events}"


# ── HTTP: agent card is reachable at the well-known path ────────────────────


@pytest.mark.asyncio
async def test_well_known_agent_card_endpoint(tmp_path):
    dev = _developer_in(tmp_path)
    app = build_app(dev, host="127.0.0.1", port=10001)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
    ) as client:
        resp = await client.get("/.well-known/agent-card.json")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["name"] == "Foci Developer"
    assert payload["version"] == A2A_AGENT_VERSION
    # Skills list comes through (JSON projection of the protobuf).
    skill_ids = [s["id"] for s in payload["skills"]]
    assert "develop" in skill_ids
    assert "investigate" in skill_ids
    # Streaming flag is the only true capability we ship in this PR.
    assert payload["capabilities"]["streaming"] is True
    assert payload["capabilities"].get("pushNotifications", False) is False


# ── Phase 4: streaming wire shape ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_executor_streams_multiple_chunks_as_distinct_artifact_events(
    tmp_path,
):
    """Phase 4's load-bearing test: when `developer.send_stream` yields
    N chunks, the executor emits N distinct `TaskArtifactUpdateEvent`s
    (each with `append=True, last_chunk=False`) plus one terminal frame
    (`append=True, last_chunk=True`, empty parts). This is what a
    streaming A2A client sees on the wire — `artifact_update` events
    arriving as the model produces tokens, not all at once after the
    full turn completes.

    Pre-Phase-4 the executor emitted exactly one artifact_update with
    the full response; this test pins the new behaviour as the
    contract Phase 5 (long-lived) and any future phase must preserve.
    """
    dev = _developer_in(tmp_path)

    with _patch_send_stream(dev, chunks=["alpha\n", "beta\n", "gamma"]):
        executor = DeveloperAgentExecutor(dev)
        task_id = "55555555-5555-5555-5555-555555555555"
        msg = _user_message("p", task_id=task_id, context_id="ctx-stream")
        ctx = _make_ctx(msg, task_id=task_id, context_id="ctx-stream")
        events = await _execute_and_drain(executor, ctx)

    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    chunk_events = [e for e in artifact_events if not e.last_chunk]
    terminal_events = [e for e in artifact_events if e.last_chunk]

    # 3 chunks emitted → 3 chunk artifact events on the wire.
    assert len(chunk_events) == 3, (
        f"expected 3 chunk events (one per yield); got {len(chunk_events)}"
    )
    assert [ev.artifact.parts[0].text for ev in chunk_events] == [
        "alpha\n", "beta\n", "gamma",
    ]
    # Each chunk event must carry append=True so the client's coalescer
    # appends to the same artifact instead of replacing it.
    assert all(ev.append for ev in chunk_events)
    assert all(not ev.last_chunk for ev in chunk_events)

    # Exactly one terminal frame with empty parts.
    assert len(terminal_events) == 1
    assert terminal_events[0].append is True
    assert terminal_events[0].last_chunk is True
    assert list(terminal_events[0].artifact.parts) == []

    # Status sequence ends with COMPLETED.
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_executor_partial_then_error_keeps_emitted_chunks_and_fails(
    tmp_path,
):
    """When `send_stream` raises mid-stream (BackendCalledProcessError
    after some chunks), the chunks already emitted as `artifact_update`
    events stay visible to the client (A2A artifacts are append-only)
    and the terminal status is FAILED — no terminal `last_chunk=True`
    frame, no COMPLETED.

    Design doc §3.3 / §4.2 partial-then-error semantics. This is the
    consumer-side proof of the executor's exception handling that
    matches what `_run_stream` produces in Phase 2.
    """
    from src.agents.developer import Chunk as _Chunk

    async def fake_stream(sid, prompt):
        yield _Chunk(text="partial-1\n")
        yield _Chunk(text="partial-2\n")
        raise BackendCalledProcessError(
            binary="claude",
            returncode=1,
            stderr="boom",
            stdout="",
            session_id=sid,
        )

    dev = _developer_in(tmp_path)
    with patch.object(dev, "send_stream", side_effect=fake_stream):
        executor = DeveloperAgentExecutor(dev)
        task_id = "66666666-6666-6666-6666-666666666666"
        msg = _user_message("p", task_id=task_id, context_id="ctx-partial")
        ctx = _make_ctx(msg, task_id=task_id, context_id="ctx-partial")
        events = await _execute_and_drain(executor, ctx)

    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    # Two chunk events emitted before the error; partial-stream stays.
    chunk_events = [e for e in artifact_events if not e.last_chunk]
    assert len(chunk_events) == 2
    assert [ev.artifact.parts[0].text for ev in chunk_events] == [
        "partial-1\n", "partial-2\n",
    ]
    # No terminal `last_chunk=True` frame on the FAILED path — the
    # FAILED status update is the wire signal.
    assert all(not e.last_chunk for e in artifact_events)

    # Final status is FAILED, not COMPLETED. The status message carries
    # the BackendCalledProcessError tail.
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_FAILED


# ── Phase 5: long-lived multi-turn via Message.extensions ───────────────────
#
# Phase 5 lets clients opt into stateful multi-turn Tasks by including
# `https://foci.dev/a2a/extensions/long-lived/v1` in Message.extensions
# on the first SendMessage. The executor then ends each turn in
# INPUT_REQUIRED (interrupted, not terminal) instead of COMPLETED. The
# SDK's ActiveTask keeps the task alive and dispatches follow-up
# messages with the same task_id back into a new execute() call — true
# multi-turn under one Task, matching the spec's stateful Task model.


from src.runtime.developer_a2a_server import LONG_LIVED_EXT_URI


def _user_message_with_long_lived(text: str, *, task_id: str = "",
                                   context_id: str = "") -> Message:
    """Same as `_user_message` but adds the long-lived extension URI
    to opt in. Used by Phase 5 tests to simulate a client that wants
    multi-turn under one task_id."""
    msg = _user_message(text, task_id=task_id, context_id=context_id)
    msg.extensions.append(LONG_LIVED_EXT_URI)
    return msg


@pytest.mark.asyncio
async def test_executor_first_turn_with_long_lived_uri_ends_input_required(
    tmp_path,
):
    """Phase 5 happy path: client opts into long-lived via
    Message.extensions on the first turn → executor ends the turn in
    INPUT_REQUIRED instead of COMPLETED. SDK treats INPUT_REQUIRED as
    interrupted (not terminal), so the ActiveTask stays alive and
    accepts follow-up messages on the same task_id.
    """
    dev = _developer_in(tmp_path)
    with _patch_send_stream(dev, return_value="long-lived reply"):
        executor = DeveloperAgentExecutor(dev)
        task_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        msg = _user_message_with_long_lived(
            "first turn", task_id=task_id, context_id="ctx-long",
        )
        ctx = _make_ctx(msg, task_id=task_id, context_id="ctx-long")
        events = await _execute_and_drain(executor, ctx)

    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_INPUT_REQUIRED, (
        f"expected INPUT_REQUIRED; got {status_events[-1].status.state}. "
        f"Long-lived dispatch did not engage."
    )
    assert _TS.TASK_STATE_COMPLETED not in [
        s.status.state for s in status_events
    ], "long-lived task should NOT terminate with COMPLETED"


@pytest.mark.asyncio
async def test_executor_first_turn_without_uri_still_completes_normally(
    tmp_path,
):
    """Backwards-compat: a client that doesn't include the long-lived
    URI gets the existing one-shot behaviour (COMPLETED). PR #456 /
    Phase 4 clients keep working as-is. Explicit pin against
    accidentally making long-lived the default."""
    dev = _developer_in(tmp_path)
    with _patch_send_stream(dev, return_value="one-shot reply"):
        executor = DeveloperAgentExecutor(dev)
        task_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        msg = _user_message(
            "first turn", task_id=task_id, context_id="ctx-oneshot",
        )
        ctx = _make_ctx(msg, task_id=task_id, context_id="ctx-oneshot")
        events = await _execute_and_drain(executor, ctx)

    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_COMPLETED
    assert _TS.TASK_STATE_INPUT_REQUIRED not in [
        s.status.state for s in status_events
    ], (
        "one-shot task accidentally hit INPUT_REQUIRED — long-lived "
        "is leaking into default-mode dispatch"
    )


@pytest.mark.asyncio
async def test_executor_followup_turn_implicit_long_lived(tmp_path):
    """Stickiness + follow-up context_id source: a follow-up turn
    (current_task in INPUT_REQUIRED state) is treated as long-lived
    REGARDLESS of whether the new Message includes the URI, AND the
    foci Session is resolved via the resumed task's own
    `context_id` rather than `context.context_id`.

    Per design doc §4.1 the long-lived decision is sticky for the
    Task's lifetime — a client that forgot the URI on turn 3
    doesn't downgrade an active long-lived Task.

    The context_id-source half pins this: when a follow-up Message
    omits `context_id`, the SDK's RequestContext auto-generates a
    fresh UUID for `context.context_id` (see
    `RequestContext._check_or_generate_context_id`). That UUID is
    NOT the conversation handle — it's a fresh allocation that has
    nothing to do with the prior turn. The executor MUST instead
    read `current_task.context_id`, which is the authoritative
    handle the prior turn established. Without this, the executor
    would call `find_or_new(task_slug=<random uuid>, session_id=
    <existing task_id>)` and raise ValueError on the duplicate id.

    Asserted by:
    - Pre-seeding a Session with `task_slug="ctx-followup"`,
      matching the prior task's `context_id`.
    - Building the follow-up RequestContext with `context_id=""`
      so the SDK auto-generates a UUID for `context.context_id` —
      forcing the executor down the `task.context_id` path.
    - Verifying `dev.send` was driven against the pre-seeded
      Session, not a fresh one.
    """
    from a2a.types.a2a_pb2 import TaskState as _TS
    dev = _developer_in(tmp_path)
    # Pre-seed a Session under the slug the prior task carries. The
    # executor's fallback should find this one rather than allocate
    # a fresh Session (which would also collide on session_id).
    pre = dev.new_session(
        session_id="cccccccc-cccc-cccc-cccc-cccccccccccc",
        task_slug="ctx-followup",
    )
    prior_task = A2ATask()
    prior_task.id = pre
    prior_task.context_id = "ctx-followup"
    prior_task.status.state = _TS.TASK_STATE_INPUT_REQUIRED

    captured: List[tuple[str, str]] = []

    def fake_send(sid, prompt):
        captured.append((sid, prompt))
        return "followup reply"

    with _patch_send_stream(dev, side_effect=fake_send):
        executor = DeveloperAgentExecutor(dev)
        # Follow-up message: NO long-lived URI in extensions AND
        # NO context_id — both fallbacks must engage.
        msg = _user_message(
            "follow-up turn",
            task_id=prior_task.id,
        )
        ctx = _make_ctx(
            msg, task_id=prior_task.id,
            context_id="",
            current_task=prior_task,
        )
        events = await _execute_and_drain(executor, ctx)

    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events[-1].status.state == _TS.TASK_STATE_INPUT_REQUIRED, (
        "follow-up turn (current_task=INPUT_REQUIRED) was downgraded "
        "to one-shot — stickiness invariant broken"
    )
    # The fallback routed to the pre-seeded Session, not a new one.
    assert captured == [(pre, "follow-up turn")], (
        f"executor's context_id fallback did not engage: send was "
        f"driven with {captured}, expected the pre-seeded session "
        f"{pre!r}. A follow-up message with empty context_id should "
        f"resolve via current_task.context_id."
    )
    assert len(dev.list_sessions()) == 1, (
        f"executor allocated a second Session instead of reusing the "
        f"pre-seeded one ({len(dev.list_sessions())} sessions); "
        f"context_id fallback regressed"
    )


@pytest.mark.asyncio
async def test_executor_followup_turn_does_not_re_emit_task_event(tmp_path):
    """On a follow-up turn, the executor MUST NOT enqueue a fresh
    `Task` event — the task already exists in the SDK's task store,
    re-emitting would (a) duplicate the wire-visible task creation
    and (b) reset history that the SDK's consumer is tracking. Asserts
    no Task events come from the executor on follow-up.

    Pinned because the natural shape of the executor (mint a task,
    enqueue, work on it) hides this — the follow-up branch must
    explicitly skip the enqueue.
    """
    from a2a.types.a2a_pb2 import TaskState as _TS
    dev = _developer_in(tmp_path)
    prior_task = A2ATask()
    prior_task.id = "dddddddd-dddd-dddd-dddd-dddddddddddd"
    prior_task.context_id = "ctx-no-reemit"
    prior_task.status.state = _TS.TASK_STATE_INPUT_REQUIRED

    with _patch_send_stream(dev, return_value="ok"):
        executor = DeveloperAgentExecutor(dev)
        msg = _user_message(
            "follow-up", task_id=prior_task.id,
            context_id="ctx-no-reemit",
        )
        ctx = _make_ctx(
            msg, task_id=prior_task.id,
            context_id="ctx-no-reemit",
            current_task=prior_task,
        )
        events = await _execute_and_drain(executor, ctx)

    type_names = [type(e).__name__ for e in events]
    task_events = [n for n in type_names if n == "Task"]
    assert len(task_events) == 0, (
        f"executor re-emitted a Task event on follow-up turn "
        f"({len(task_events)} Task events seen). Should be zero — "
        f"the SDK already has the task in its store."
    )


def test_agent_card_advertises_long_lived_extension():
    """The agent card MUST advertise the long-lived extension under
    `capabilities.extensions` with `required=False` so:
    - Clients introspecting the card programmatically can discover it
    - Clients that don't know about it still get a working agent
      (one-shot mode) — `required=True` would break PR #456 clients
    """
    card = make_agent_card("127.0.0.1", 10001)
    extensions = list(card.capabilities.extensions)
    assert len(extensions) >= 1, (
        "agent card has no extensions — long-lived dispatch isn't "
        "discoverable to programmatic clients"
    )
    long_lived_ext = next(
        (e for e in extensions if e.uri == LONG_LIVED_EXT_URI),
        None,
    )
    assert long_lived_ext is not None, (
        f"long-lived extension {LONG_LIVED_EXT_URI!r} not in agent "
        f"card extensions: {[e.uri for e in extensions]}"
    )
    assert long_lived_ext.required is False, (
        "long-lived extension must NOT be required — clients ignoring "
        "it must still get a working agent (one-shot mode). "
        "required=True breaks every PR #456 client."
    )


# ── auth: bearer-token middleware + agent-card advertisement ────────────────


def test_agent_card_no_auth_by_default():
    """Default `make_agent_card` doesn't advertise any security scheme
    — back-compat with existing callers (tests, dev-mode 127 binds)."""
    card = make_agent_card("127.0.0.1", 10001)
    assert len(card.security_schemes) == 0
    assert len(card.security_requirements) == 0


def test_agent_card_advertises_bearer_when_required():
    """`require_auth=True` registers an HTTP Bearer scheme and lists
    it as a requirement on every endpoint."""
    card = make_agent_card("127.0.0.1", 10001, require_auth=True)
    assert BEARER_SCHEME_NAME in card.security_schemes
    scheme_msg = card.security_schemes[BEARER_SCHEME_NAME]
    # The HTTP-auth oneof is selected, with `scheme="bearer"` (the
    # OpenAPI-aligned wire identifier A2A clients dispatch on).
    assert scheme_msg.WhichOneof("scheme") == "http_auth_security_scheme"
    assert scheme_msg.http_auth_security_scheme.scheme == "bearer"
    # Exactly one requirement, listing the bearer scheme.
    assert len(card.security_requirements) == 1
    assert BEARER_SCHEME_NAME in card.security_requirements[0].schemes


@pytest.mark.asyncio
async def test_jsonrpc_endpoint_requires_bearer_when_token_set(tmp_path):
    """Hitting `/` (the JSON-RPC endpoint) without an Authorization
    header returns 401."""
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401
    # WWW-Authenticate header tells RFC-compliant clients which scheme
    # to retry under.
    assert "Bearer" in resp.headers.get("WWW-Authenticate", "")


@pytest.mark.asyncio
async def test_jsonrpc_endpoint_rejects_wrong_token(tmp_path):
    """Wrong token also yields 401, never 200 — even though the
    request body would otherwise be a valid JSON-RPC envelope."""
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": "Bearer wrong"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_jsonrpc_endpoint_accepts_correct_token(tmp_path):
    """The right token gets past the auth gate AND reaches the
    JSON-RPC handler. We don't probe the method itself (covered
    elsewhere); we want a 200 with a recognizable JSON-RPC envelope
    proving the request flowed through middleware and the SDK's
    request handler shaped a response — `!= 401` would also pass on
    a 500 from a downstream crash, hiding regressions."""
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": "Bearer s3cret"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 200
    payload = resp.json()
    # JSON-RPC 2.0 envelope: either {result: ...} or {error: ...}.
    # Sending an empty envelope means the SDK rejects it with an
    # error — that's fine; what matters is that the handler
    # produced a JSON-RPC-shaped response instead of a 500/auth
    # rejection.
    assert "jsonrpc" in payload or "error" in payload


@pytest.mark.asyncio
async def test_well_known_agent_card_unauthenticated_when_token_set(tmp_path):
    """The well-known agent card endpoint stays public even when
    auth is configured — clients need to read it before they know
    HOW to authenticate."""
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
    ) as client:
        # No Authorization header — should still succeed.
        resp = await client.get("/.well-known/agent-card.json")
    assert resp.status_code == 200
    payload = resp.json()
    # Card now also advertises the Bearer requirement.
    assert "securitySchemes" in payload
    assert BEARER_SCHEME_NAME in payload["securitySchemes"]


# ── auth: refuse-to-bind guard on the click entrypoint ─────────────────────


def test_main_refuses_non_loopback_without_auth(tmp_path):
    """Bind to a public host without `--bearer-token` and without
    `--allow-no-auth` ⇒ click usage error, no server starts.
    `tmp_path / "data"` keeps the test from touching the operator's
    real persistence dir."""
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "0.0.0.0",
            "--data-dir", str(tmp_path / "data"),
        ],
    )
    assert result.exit_code != 0
    # The UsageError text mentions both the offending host and the
    # available escape hatches so the operator knows how to proceed.
    assert "0.0.0.0" in result.output
    assert "--bearer-token" in result.output


def test_main_refuses_when_env_var_unset(tmp_path):
    """`--bearer-token-env FOO` with FOO unset ⇒ usage error, not a
    silent fallback to no-auth."""
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "127.0.0.1",
            "--data-dir", str(tmp_path / "data"),
            "--bearer-token-env", "DEFINITELY_NOT_SET_VAR_XYZ",
        ],
        env={},  # ensure the var is absent
    )
    assert result.exit_code != 0
    assert "DEFINITELY_NOT_SET_VAR_XYZ" in result.output


def test_main_rejects_both_token_args(tmp_path):
    """`--bearer-token` and `--bearer-token-env` together ⇒ usage
    error — operator's intent is ambiguous."""
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "127.0.0.1",
            "--data-dir", str(tmp_path / "data"),
            "--bearer-token", "literal",
            "--bearer-token-env", "SOME_VAR",
        ],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


# ── auth: Authorization header parser shape ─────────────────────────────────


@pytest.mark.parametrize("header,reason", [
    ("", "empty header"),
    ("Bearer", "scheme without token (no space)"),
    ("Basic xyz", "wrong scheme"),
    ("Bearer ", "trailing space, empty token"),
    (" Bearer foo", "leading whitespace"),
    ("Bearer  foo", "double space (lenient parse would accept 'foo' — must reject)"),
    ("Bearer foo ", "trailing whitespace after token"),
    ("Bearer foo bar", "token containing whitespace (multi-word)"),
])
def test_extract_bearer_rejects_malformed_headers(header, reason):
    """The parser must reject every shape that isn't exactly
    `Bearer <token>` with one ASCII space and no surrounding
    whitespace. Pinning every malformed shape so a future regression
    that loosens the parser surfaces here."""
    from src.runtime._a2a_auth import _extract_bearer
    assert _extract_bearer(header) is None, f"should reject: {reason}"


@pytest.mark.parametrize("header,expected", [
    ("Bearer s3cret", "s3cret"),
    # Case-insensitive scheme name per RFC 6750.
    ("bearer s3cret", "s3cret"),
    ("BEARER s3cret", "s3cret"),
    ("BeArEr s3cret", "s3cret"),
])
def test_extract_bearer_accepts_well_formed(header, expected):
    """Well-formed `Bearer <token>` is accepted; scheme name match
    is case-insensitive but the token is not normalised."""
    from src.runtime._a2a_auth import _extract_bearer
    assert _extract_bearer(header) == expected


@pytest.mark.asyncio
async def test_jsonrpc_endpoint_rejects_lowercase_bearer_with_wrong_token(tmp_path):
    """End-to-end: a request with `Authorization: bearer wrong`
    (lowercase scheme + wrong token) reaches the middleware and is
    rejected with 401. Pins that scheme-name-case-insensitivity
    doesn't accidentally bypass the comparison.
    """
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": "bearer wrong"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_well_known_agent_card_rejects_non_get_methods_under_auth(tmp_path):
    """The public-path bypass is method-scoped: only GET/HEAD on the
    agent-card path skip auth. POST/PUT/DELETE on the same path go
    through the bearer check. Today the route handler doesn't accept
    those methods anyway (they'll 405), but the middleware must fail
    closed before the routing layer — so a future change can't
    accidentally expose a sensitive handler at the same path.
    """
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, bearer_token="s3cret",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
    ) as client:
        # POST without auth → 401 (NOT 405). The middleware fails
        # closed before the router can decide POST is unsupported.
        resp = await client.post("/.well-known/agent-card.json", json={})
    assert resp.status_code == 401


# ── executor: cancel() interrupts in-flight send and emits CANCELED ─────────


@pytest.mark.asyncio
async def test_executor_cancel_with_no_current_task_is_silent(tmp_path):
    """Cancel arriving before any SendMessage has allocated a Task ⇒
    the SDK passes `current_task=None`. The executor returns silently;
    no events are emitted (the SDK request handler treats this as
    'no Task to cancel, ack the operation').
    """
    dev = _developer_in(tmp_path)
    executor = DeveloperAgentExecutor(dev)
    msg = _user_message("hi", task_id="ttttt", context_id="ctx")
    ctx = _make_ctx(
        msg, task_id="ttttt", context_id="ctx", current_task=None,
    )
    queue = EventQueue()
    try:
        await executor.cancel(ctx, queue)
        events = await _drain(queue)
    finally:
        await queue.close()
    assert events == []


@pytest.mark.asyncio
async def test_executor_cancel_emits_canceled_status(tmp_path):
    """Cancel against an existing context_id calls
    `developer.cancel(sid)` AND emits a CANCELED status update.
    Patches `developer.cancel` so we don't need a real subprocess —
    we just want to see the wiring fire."""
    from unittest.mock import MagicMock

    dev = _developer_in(tmp_path)
    pre_sid = dev.new_session(task_slug="ctx-cancel")
    cancel_calls: List[str] = []

    def fake_cancel(sid: str) -> bool:
        cancel_calls.append(sid)
        return True

    # current_task carries the Task we'd cancel — populated as if a
    # SendMessage already opened it.
    current_task = A2ATask(id="task-being-cancelled", context_id="ctx-cancel")
    msg = _user_message("ignored", task_id="task-being-cancelled",
                        context_id="ctx-cancel")
    ctx = _make_ctx(
        msg, task_id="task-being-cancelled",
        context_id="ctx-cancel", current_task=current_task,
    )
    with patch.object(dev, "cancel", side_effect=fake_cancel):
        executor = DeveloperAgentExecutor(dev)
        queue = EventQueue()
        try:
            await executor.cancel(ctx, queue)
            events = await _drain(queue)
        finally:
            await queue.close()

    # The agent.cancel was called with the Session id resolved by
    # context_id (NOT the A2A task id, which can differ from the
    # foci Session id — see the multi-turn pattern docstring).
    assert cancel_calls == [pre_sid]
    # Final status is CANCELED.
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events
    final = status_events[-1]
    assert final.status.state == _TS.TASK_STATE_CANCELED


@pytest.mark.asyncio
async def test_executor_cancel_against_unknown_context_still_emits_canceled(
    tmp_path,
):
    """Cancel against a context_id with no matching Session: don't
    invoke `developer.cancel`, but DO emit CANCELED so the client
    sees a clean terminal state.
    """
    from unittest.mock import MagicMock

    dev = _developer_in(tmp_path)
    cancel_mock = MagicMock(return_value=False)

    current_task = A2ATask(id="task-nope", context_id="never-allocated")
    msg = _user_message("ignored", task_id="task-nope",
                        context_id="never-allocated")
    ctx = _make_ctx(
        msg, task_id="task-nope",
        context_id="never-allocated", current_task=current_task,
    )
    with patch.object(dev, "cancel", cancel_mock):
        executor = DeveloperAgentExecutor(dev)
        queue = EventQueue()
        try:
            await executor.cancel(ctx, queue)
            events = await _drain(queue)
        finally:
            await queue.close()

    # No matching Session → developer.cancel NOT called (no in-flight
    # work on the developer side).
    cancel_mock.assert_not_called()
    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert status_events
    assert status_events[-1].status.state == _TS.TASK_STATE_CANCELED


@pytest.mark.asyncio
async def test_executor_swallows_cancelled_error_no_double_status(tmp_path):
    """When `send()` raises BackendCancelledError, the execute path
    returns silently (no FAILED). Combined with the cancel path
    emitting CANCELED, the wire sees exactly one terminal status
    per cancelled task.
    """
    dev = _developer_in(tmp_path)
    pre_sid = dev.new_session(
        task_slug="ctx-doublestatus",
        session_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
    )

    # Phase 4: executor consumes `send_stream`, not `send`. Patch the
    # async-iterator surface to raise BackendCancelledError when
    # consumed — same shape the real code path takes when the
    # underlying Popen receives SIGTERM via cancel().
    async def cancelled_stream(sid, prompt):
        raise BackendCancelledError(binary="claude", session_id=sid)
        yield  # unreachable; makes this an async generator

    with patch.object(dev, "send_stream", side_effect=cancelled_stream):
        executor = DeveloperAgentExecutor(dev)
        msg = _user_message(
            "x", task_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            context_id="ctx-doublestatus",
        )
        ctx = _make_ctx(
            msg, task_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            context_id="ctx-doublestatus",
        )
        events = await _execute_and_drain(executor, ctx)

    # The first event is the Task; the executor's WORKING transition
    # may also be emitted before the exception. The KEY assertion is:
    # NO FAILED status (cancel path owns the terminal state) and NO
    # artifact (the turn never produced a response).
    from a2a.types.a2a_pb2 import TaskState as _TS
    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    assert artifact_events == []
    # No FAILED status — the cancel path on the other side handles
    # the terminal CANCELED. If we saw FAILED here AND CANCELED on the
    # cancel side, the client gets two terminal statuses for one task.
    assert all(
        e.status.state != _TS.TASK_STATE_FAILED for e in status_events
    ), f"saw FAILED in {[e.status.state for e in status_events]}"
    # The cancel() path on the executor's other arm is what emits
    # CANCELED. If execute() ALSO emitted CANCELED, the client would
    # see two terminal statuses for one task — same double-status bug
    # in a different shape. The BackendCancelledError arm must be
    # silent.
    assert all(
        e.status.state != _TS.TASK_STATE_CANCELED for e in status_events
    ), f"execute() leaked CANCELED: {[e.status.state for e in status_events]}"


@pytest.mark.asyncio
async def test_executor_cancel_mid_turn_thread_safety(tmp_path):
    """End-to-end-ish: a long-running send() is interrupted by a
    concurrent cancel() from another thread. We use a real
    DeveloperAgent driving a real `sleep` subprocess — the same shape
    the production wire path takes.

    Asserts (a) the send wakes up with BackendCancelledError, (b) the
    cancel emits CANCELED on the wire, (c) FAILED is never emitted.
    """
    import threading
    import time as _time

    from src.agents.developer import default_send_stream as _default_stream

    class _SleepyBackend:
        name = "sleepy"

        def send(self, session, prompt, run_argv):
            return run_argv(["sh", "-c", "sleep 30"], "")

        async def send_stream(
            self, session, prompt, run_argv, run_argv_stream,
        ):
            # Delegate to the Phase-1 fallback so the sync sleep `send`
            # IS the work — `default_send_stream` calls send() via
            # `asyncio.to_thread`, which routes through `_run` and
            # registers the Popen for `cancel()` to find.
            del run_argv_stream
            async for s in _default_stream(self, session, prompt, run_argv):
                yield s

    dev = DeveloperAgent(
        backends={"sleepy": _SleepyBackend()},
        default_backend="sleepy",
        timeout=10.0,
        data_dir=tmp_path,
    )
    executor = DeveloperAgentExecutor(dev)

    sid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    msg = _user_message("x", task_id=sid, context_id="ctx-midturn")
    ctx = _make_ctx(msg, task_id=sid, context_id="ctx-midturn")

    queue = EventQueue()
    try:
        # Run execute on the main event loop; spawn a thread that
        # waits for the in-flight Popen, then issues a cancel.
        cancel_done = threading.Event()

        def cancel_when_inflight():
            # Wait for _run to register the Popen.
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                if dev._inflight:
                    break
                _time.sleep(0.02)
            else:
                return  # never armed; the test will fail downstream
            # Resolve the Session id from the context_id and cancel.
            target = dev.session_for_slug("ctx-midturn")
            if target is not None:
                dev.cancel(target)
            cancel_done.set()

        canceller = threading.Thread(target=cancel_when_inflight)
        canceller.start()
        # `executor.execute` blocks until send() raises BackendCancelled.
        await asyncio.wait_for(
            executor.execute(ctx, queue), timeout=10.0,
        )
        canceller.join(timeout=2.0)
        events = await _drain(queue)
    finally:
        await queue.close()

    from a2a.types.a2a_pb2 import TaskState as _TS
    status_events = [
        e for e in events if type(e).__name__ == "TaskStatusUpdateEvent"
    ]
    # No FAILED — that's the load-bearing assertion: the cancel
    # exception arm in execute() must swallow the error so the wire
    # doesn't see FAILED for what's already a CANCELED-shaped flow.
    assert all(
        e.status.state != _TS.TASK_STATE_FAILED for e in status_events
    ), [e.status.state for e in status_events]
    # And no artifact came through (the turn was killed before reply).
    artifact_events = [
        e for e in events if type(e).__name__ == "TaskArtifactUpdateEvent"
    ]
    assert artifact_events == []


# ── Phase 5: end-to-end multi-turn through the SDK's wire surface ──────────
#
# The unit tests above pin the executor's per-turn behaviour on synthetic
# `current_task` state — they prove that GIVEN an INPUT_REQUIRED follow-up
# context, the executor does the right thing. This e2e test pins the
# external dependency: that the SDK's request handler + ActiveTask actually
# assemble that follow-up context on its own when the client reuses
# `Message.task_id` after a prior turn ended INPUT_REQUIRED.
#
# Specifically caught here that the unit tests do NOT cover:
# - The SDK's `DefaultRequestHandler` finds the existing task in its store
#   on turn 2 and does NOT reject it (INPUT_REQUIRED ∉ TERMINAL_TASK_STATES).
# - The SDK's `SimpleRequestContextBuilder` populates `context.current_task`
#   with the prior INPUT_REQUIRED task on turn 2, which is the signal our
#   executor reads to enter the `is_followup` branch.
# - Both turns route to the SAME foci Session (context_id continuity).
#
# Driven through the SDK client (`a2a.client.create_client`) rather than
# `A2ABackend` — A2ABackend deliberately allocates a fresh task_id per turn
# (see module docstring on `a2a_backend.py`) and never sets
# `Message.extensions`, so it can't exercise this code path. We use the
# JSON-RPC transport directly, just over `httpx.ASGITransport` rather than
# a real port.


@pytest.mark.asyncio
async def test_long_lived_multi_turn_e2e_via_sdk_wire_surface(tmp_path):
    """Two `SendMessage` requests carrying the same `task_id`, the first
    opting into long-lived dispatch via `Message.extensions`. Both must
    reach `execute()` and route to the same foci Session, and each turn
    must end in INPUT_REQUIRED (sticky on turn 2 even though the second
    Message omits the URI).
    """
    from uuid import uuid4

    from a2a.client import (
        A2ACardResolver,
        ClientConfig,
        create_client,
    )

    dev = _developer_in(tmp_path)
    server_send_calls: List[tuple[str, str]] = []

    async def fake_server_stream(sid, prompt):
        server_send_calls.append((sid, prompt))
        yield Chunk(text=f"reply-to-{prompt}")

    base_url = "http://127.0.0.1:10001"

    with patch.object(dev, "send_stream", side_effect=fake_server_stream):
        app = build_app(dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url=base_url,
            follow_redirects=False,
        ) as http:
            resolver = A2ACardResolver(httpx_client=http, base_url=base_url)
            agent_card = await resolver.get_agent_card()
            client = await create_client(
                agent=agent_card,
                client_config=ClientConfig(streaming=True, httpx_client=http),
            )
            try:
                # ── Turn 1: opt in via Message.extensions ──────────────
                msg1 = Message(
                    message_id=uuid4().hex,
                    role=Role.ROLE_USER,
                    parts=[Part(text="first turn")],
                    context_id="ctx-e2e-long-lived",
                )
                msg1.extensions.append(LONG_LIVED_EXT_URI)

                turn1_task_id: str | None = None
                turn1_states: List[int] = []
                async for chunk in client.send_message(
                    SendMessageRequest(message=msg1),
                ):
                    kind = chunk.WhichOneof("payload")
                    if kind == "task" and chunk.task.id:
                        turn1_task_id = chunk.task.id
                    elif kind == "status_update":
                        turn1_states.append(chunk.status_update.status.state)

                assert turn1_task_id, (
                    "no Task event seen on turn 1 — handler didn't allocate a "
                    "task (or our executor never enqueued one)"
                )
                assert turn1_states[-1] == TaskState.TASK_STATE_INPUT_REQUIRED, (
                    f"turn 1 final status was {turn1_states[-1]} "
                    f"(history: {turn1_states}); expected INPUT_REQUIRED. "
                    f"Long-lived opt-in did not engage end-to-end."
                )

                # ── Turn 2: same task_id, NO extension URI ─────────────
                # The SDK must look up the existing task by task_id, see
                # it's interrupted (not terminal), and dispatch a fresh
                # execute() call with `context.current_task` set to the
                # prior INPUT_REQUIRED task. Our executor reads that and
                # stays long-lived. Stickiness is what's pinned here.
                #
                # `context_id` carried forward to mirror real long-lived
                # clients (cf. A2ABackend which sets it on every turn).
                # The SDK doesn't auto-populate it from the existing
                # task, so omitting it here would steer the executor's
                # `find_or_new(task_slug=None, session_id=task_id)` into
                # the new-session path with a duplicate id — orthogonal
                # to what this test is pinning.
                msg2 = Message(
                    message_id=uuid4().hex,
                    role=Role.ROLE_USER,
                    parts=[Part(text="second turn")],
                    task_id=turn1_task_id,
                    context_id="ctx-e2e-long-lived",
                )

                turn2_states: List[int] = []
                async for chunk in client.send_message(
                    SendMessageRequest(message=msg2),
                ):
                    kind = chunk.WhichOneof("payload")
                    if kind == "status_update":
                        turn2_states.append(chunk.status_update.status.state)

                assert turn2_states, (
                    "turn 2 produced no status updates — the SDK most likely "
                    "rejected the reused task_id (regression: did "
                    "INPUT_REQUIRED slip into TERMINAL_TASK_STATES, or did "
                    "the executor end turn 1 in COMPLETED?)"
                )
                assert turn2_states[-1] == TaskState.TASK_STATE_INPUT_REQUIRED, (
                    f"turn 2 final status was {turn2_states[-1]}; expected "
                    f"INPUT_REQUIRED. Stickiness invariant broken: a "
                    f"follow-up message without the URI got downgraded to "
                    f"one-shot."
                )
            finally:
                await client.close()

    # Both prompts reached the developer in order.
    assert [p for _, p in server_send_calls] == ["first turn", "second turn"], (
        f"server saw {server_send_calls}; expected both turns to reach "
        f"execute() in order"
    )
    # Same foci Session for both turns — context_id continuity through the
    # SDK's task-store lookup, not just task_id pass-through. This is the
    # property that makes long-lived "one Task = one conversation".
    server_sids = {sid for sid, _ in server_send_calls}
    assert len(server_sids) == 1, (
        f"expected one server-side foci Session for the multi-turn flow, "
        f"got {server_sids}"
    )


# ── auth: OAuth2 / OIDC agent-card advertisement ────────────────────────────


def _oauth2_advertised_only() -> "OAuth2Config":  # type: ignore[name-defined]
    """An OAuth2 config we can advertise on the card without the
    validator actually trying to fetch keys. `jwks_path=` pointing at
    a path that may not exist is fine for advertisement-only tests
    that never invoke the validator. Test functions using this for
    middleware also pass a static path the test wrote first.
    """
    from pathlib import Path

    from src.runtime._a2a_oauth import OAuth2Config

    return OAuth2Config(
        issuer="https://idp.example.com/",
        audience="foci-developer-test",
        jwks_path=Path("/tmp/fake-jwks-not-loaded.json"),
        token_url="https://idp.example.com/oauth/token",
        authorization_url="https://idp.example.com/oauth/authorize",
        scopes={"a2a:invoke": "Drive the Foci Developer over A2A"},
    )


def test_agent_card_advertises_oauth2_when_configured():
    """`oauth2_config` registers an OAuth2 scheme with the configured
    flow URLs + scopes, and adds an "any-of" requirement entry."""
    cfg = _oauth2_advertised_only()
    card = make_agent_card("127.0.0.1", 10001, oauth2_config=cfg)
    # Scheme registered as oauth2_security_scheme in the oneof.
    assert OAUTH2_SCHEME_NAME in card.security_schemes
    scheme_msg = card.security_schemes[OAUTH2_SCHEME_NAME]
    assert scheme_msg.WhichOneof("scheme") == "oauth2_security_scheme"
    # `authorization_url` is set ⇒ authorization_code flow advertised.
    ac = scheme_msg.oauth2_security_scheme.flows.authorization_code
    assert ac.authorization_url == cfg.authorization_url
    assert ac.token_url == cfg.token_url
    assert dict(ac.scopes) == cfg.scopes
    # The requirement entry lists this scheme; scopes appear in the
    # requirement so a client knows what it must request.
    assert len(card.security_requirements) == 1
    req = card.security_requirements[0]
    assert OAUTH2_SCHEME_NAME in req.schemes
    assert list(req.schemes[OAUTH2_SCHEME_NAME].list) == ["a2a:invoke"]


def test_agent_card_advertises_oauth2_client_credentials_when_no_authz_url():
    """Token-URL only (no authorization_url) ⇒ client_credentials flow.
    The most common shape for service-to-service A2A — no human
    in the loop, just two services swapping a token for an
    access_token.
    """
    from pathlib import Path

    from src.runtime._a2a_oauth import OAuth2Config

    cfg = OAuth2Config(
        issuer="https://idp.example.com/",
        audience="foci-developer-test",
        jwks_path=Path("/tmp/fake-jwks-not-loaded.json"),
        token_url="https://idp.example.com/oauth/token",
        scopes={"a2a:invoke": "Drive the Foci Developer over A2A"},
    )
    card = make_agent_card("127.0.0.1", 10001, oauth2_config=cfg)
    scheme = card.security_schemes[OAUTH2_SCHEME_NAME].oauth2_security_scheme
    cc = scheme.flows.client_credentials
    assert cc.token_url == cfg.token_url
    assert dict(cc.scopes) == cfg.scopes
    # authorization_code flow not populated.
    assert scheme.flows.authorization_code.token_url == ""


def test_agent_card_advertises_openid_connect_when_configured():
    """`oidc_config` registers an OpenIdConnect scheme whose
    `open_id_connect_url` echoes the discovery URL the operator
    advertised — clients then fetch that URL to learn the rest
    (jwks_uri, token_endpoint, …) themselves.
    """
    from src.runtime._a2a_oauth import OIDCConfig

    cfg = OIDCConfig(
        discovery_url=(
            "https://idp.example.com/.well-known/openid-configuration"
        ),
        audience="foci-developer-test",
    )
    card = make_agent_card("127.0.0.1", 10001, oidc_config=cfg)
    assert OIDC_SCHEME_NAME in card.security_schemes
    scheme_msg = card.security_schemes[OIDC_SCHEME_NAME]
    assert scheme_msg.WhichOneof("scheme") == "open_id_connect_security_scheme"
    assert (
        scheme_msg.open_id_connect_security_scheme.open_id_connect_url
        == cfg.discovery_url
    )
    # One any-of requirement listing the OIDC scheme.
    assert len(card.security_requirements) == 1
    assert OIDC_SCHEME_NAME in card.security_requirements[0].schemes


def test_agent_card_bearer_and_oauth2_coexist_as_alternatives():
    """A server with both static-bearer AND OAuth2 advertises both
    schemes as separate any-of requirement entries — clients pick
    whichever one they support.
    """
    cfg = _oauth2_advertised_only()
    card = make_agent_card(
        "127.0.0.1", 10001, require_auth=True, oauth2_config=cfg,
    )
    assert BEARER_SCHEME_NAME in card.security_schemes
    assert OAUTH2_SCHEME_NAME in card.security_schemes
    # Two separate requirement entries (any-of), each with one scheme.
    assert len(card.security_requirements) == 2
    schemes_in_reqs = [
        set(r.schemes.keys()) for r in card.security_requirements
    ]
    assert {BEARER_SCHEME_NAME} in schemes_in_reqs
    assert {OAUTH2_SCHEME_NAME} in schemes_in_reqs


# ── auth: JWT generation helpers for middleware tests ───────────────────────


def _generate_rsa_keypair(kid: str = "test-key-1"):
    """Return (private_pem_str, jwk_dict) for an RSA test key.

    Spawning a real RSA key per test is slower than a static fixture
    but keeps the tests self-contained — no checked-in secrets, no
    coupling to a global fixture's lifetime, no risk of two tests
    accidentally signing with the same key and shadowing a bug.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jwt.algorithms import RSAAlgorithm

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    jwk = json.loads(RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["alg"] = "RS256"
    jwk["use"] = "sig"
    return priv_pem, jwk


def _make_jwt(
    *,
    private_pem: str,
    issuer: str,
    audience: str,
    kid: str = "test-key-1",
    expires_in: int = 60,
    not_before: int = -5,
    extra_claims: dict | None = None,
):
    """Mint a JWT signed with `private_pem` for testing."""
    import time as _time

    import jwt as _jwt

    now = int(_time.time())
    payload = {
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "nbf": now + not_before,
        "exp": now + expires_in,
        "sub": "test-user",
    }
    if extra_claims:
        payload.update(extra_claims)
    return _jwt.encode(
        payload, private_pem, algorithm="RS256", headers={"kid": kid},
    )


def _jwks_app(jwks_keys, *, issuer: str | None = None, jwks_path: str = "/jwks"):
    """Build a Starlette app that serves a JWKS document at `jwks_path`
    and (optionally) an OIDC discovery doc at
    `/.well-known/openid-configuration`. Used as the ASGI peer for
    `httpx.ASGITransport` injection in middleware tests.

    Tracks fetch counts so cache-hit assertions can verify the
    validator only re-fetches on TTL expiry.
    """
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    counts = {"jwks": 0, "discovery": 0}

    async def jwks_endpoint(request):
        counts["jwks"] += 1
        return JSONResponse({"keys": jwks_keys})

    routes = [Route(jwks_path, jwks_endpoint)]

    if issuer is not None:
        async def discovery_endpoint(request):
            counts["discovery"] += 1
            # Build the absolute jwks URL the way the SDK / clients
            # would — same scheme + host as the discovery URL.
            base = str(request.base_url).rstrip("/")
            return JSONResponse({
                "issuer": issuer,
                "jwks_uri": f"{base}{jwks_path}",
            })
        routes.append(Route(
            "/.well-known/openid-configuration", discovery_endpoint,
        ))

    return Starlette(routes=routes), counts


@pytest.mark.asyncio
async def test_oauth2_middleware_accepts_valid_jwt(tmp_path):
    """A request with a valid signed JWT (right issuer, audience,
    signed by a key in the JWKS) gets past the middleware and
    reaches the JSON-RPC handler with a 200."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair()
    jwks_app, _ = _jwks_app([jwk])
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"

    # Static JWKS file: write the keys to disk so the validator
    # doesn't need an httpx client. Tests for the HTTP path live
    # in test_oauth2_oidc_module below.
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer,
        audience=audience,
        jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )
    token = _make_jwt(
        private_pem=private_pem, issuer=issuer, audience=audience,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 200, resp.text


@pytest.mark.asyncio
@pytest.mark.parametrize("token_kwargs,reason", [
    # `expires_in=-300` puts `exp` well outside the 60s clock-skew
    # leeway PyJWT applies — a smaller negative would be inside the
    # leeway and silently accepted.
    ({"expires_in": -300}, "expired token"),
    ({"audience": "wrong-audience"}, "wrong audience"),
    ({"issuer": "https://attacker.example.com/"}, "wrong issuer"),
])
async def test_oauth2_middleware_rejects_bad_jwts(tmp_path, token_kwargs, reason):
    """Expired / wrong-audience / wrong-issuer JWTs must each yield
    401 — never silently accepted, never confused for a different
    failure shape."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )
    # Build the bad token with overrides on top of the valid baseline.
    overrides = dict(token_kwargs)
    bad_token = _make_jwt(
        private_pem=private_pem,
        issuer=overrides.pop("issuer", issuer),
        audience=overrides.pop("audience", audience),
        **overrides,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {bad_token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401, f"{reason}: {resp.text}"


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_invalid_signature(tmp_path):
    """A JWT signed with a key NOT in our JWKS must be rejected.
    Generates two keypairs, advertises only the first in the JWKS,
    signs the token with the second."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem_real, jwk_real = _generate_rsa_keypair()
    private_pem_attacker, jwk_attacker = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"

    # JWKS contains only the real key — but the attacker's JWT is
    # signed using their own private key. Same `kid` so key lookup
    # succeeds; signature check fails.
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk_real]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )
    forged = _make_jwt(
        private_pem=private_pem_attacker,
        issuer=issuer,
        audience=audience,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {forged}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["PS256", "PS384", "PS512"])
async def test_oauth2_middleware_accepts_rsa_pss_signed_jwt(tmp_path, algorithm):
    """Auth0 and Okta default to RSA-PSS for new tenants. A token
    signed with PS256/PS384/PS512 against an RSA JWK must validate
    just like RS256 — without PSS in the algorithm allow-list, the
    validator returned `invalid token: The specified alg value is
    not allowed` on every PSS request and broke those operators.
    """
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair(kid=f"pss-{algorithm}")
    # JWK `alg` is advisory; PyJWT picks the algorithm at decode time
    # from the token header. Setting it to the PSS variant matches
    # what real PSS-only JWKS endpoints publish.
    jwk["alg"] = algorithm
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )

    import time as _time

    import jwt as _jwt
    now = int(_time.time())
    token = _jwt.encode(
        {
            "iss": issuer,
            "aud": audience,
            "iat": now,
            "nbf": now - 5,
            "exp": now + 60,
            "sub": "test-user",
        },
        private_pem,
        algorithm=algorithm,
        headers={"kid": f"pss-{algorithm}"},
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 200, resp.text


@pytest.mark.asyncio
async def test_oidc_middleware_fetches_jwks_from_discovery(tmp_path):
    """Operator advertises only the OIDC discovery URL. The validator
    fetches the discovery doc → reads `jwks_uri` → fetches the JWKS,
    THEN validates a JWT signed with that key."""
    from src.runtime._a2a_oauth import OIDCConfig

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_app, counts = _jwks_app([jwk], issuer=issuer)

    # Discovery URL points at the fake IdP via ASGI transport.
    # `httpx.AsyncClient` with the same transport is what we inject
    # into the validator.
    idp_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=jwks_app),
        base_url="http://idp.example.com",
    )

    cfg = OIDCConfig(
        discovery_url=(
            "http://idp.example.com/.well-known/openid-configuration"
        ),
        audience=audience,
    )
    dev = _developer_in(tmp_path)
    try:
        app = build_app(
            dev,
            host="127.0.0.1",
            port=10001,
            oidc_config=cfg,
            oauth_httpx_client=idp_client,
        )
        token = _make_jwt(
            private_pem=private_pem, issuer=issuer, audience=audience,
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:10001",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            resp = await client.post(
                "/", json={"jsonrpc": "2.0", "id": 1},
            )
        assert resp.status_code == 200, resp.text
        # The discovery + JWKS endpoints were each hit at least once.
        assert counts["discovery"] >= 1
        assert counts["jwks"] >= 1
    finally:
        await idp_client.aclose()


@pytest.mark.asyncio
async def test_oidc_jwks_cached_across_requests(tmp_path):
    """Two consecutive requests must NOT cause two JWKS fetches.
    The validator's cache holds the keys for 5 min by default."""
    from src.runtime._a2a_oauth import OIDCConfig

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_app, counts = _jwks_app([jwk], issuer=issuer)

    idp_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=jwks_app),
        base_url="http://idp.example.com",
    )

    cfg = OIDCConfig(
        discovery_url=(
            "http://idp.example.com/.well-known/openid-configuration"
        ),
        audience=audience,
    )
    dev = _developer_in(tmp_path)
    try:
        app = build_app(
            dev,
            host="127.0.0.1",
            port=10001,
            oidc_config=cfg,
            oauth_httpx_client=idp_client,
        )
        token = _make_jwt(
            private_pem=private_pem, issuer=issuer, audience=audience,
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:10001",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            r1 = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
            r2 = await client.post("/", json={"jsonrpc": "2.0", "id": 2})
        assert r1.status_code == 200
        assert r2.status_code == 200
        # Exactly one JWKS fetch + one discovery fetch — cached on
        # the second call.
        assert counts["jwks"] == 1, (
            f"expected exactly one JWKS fetch across two requests, "
            f"got {counts['jwks']}"
        )
        assert counts["discovery"] == 1, (
            f"expected exactly one discovery fetch, got {counts['discovery']}"
        )
    finally:
        await idp_client.aclose()


@pytest.mark.asyncio
async def test_bearer_and_oauth2_middleware_coexist(tmp_path):
    """When both static-bearer and OAuth2 are configured, EITHER
    auth scheme passes the gate. A static token request → 200. A
    valid JWT request → 200. A neither request → 401."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001,
        bearer_token="ops-token", oauth2_config=cfg,
    )
    transport = httpx.ASGITransport(app=app)

    # Static bearer path.
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": "Bearer ops-token"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 200

    # JWT path.
    token = _make_jwt(
        private_pem=private_pem, issuer=issuer, audience=audience,
    )
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 2})
    assert resp.status_code == 200

    # Neither.
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": "Bearer wrong-and-not-a-jwt"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 3})
    assert resp.status_code == 401


# ── auth: refuse-to-bind generalises to any auth scheme ─────────────────────


def test_main_refuses_non_loopback_with_no_auth_scheme(tmp_path):
    """Same fail-closed behaviour as the bearer-only test, but
    without ANY auth flag set. The refuse-to-bind logic checks
    "is some auth configured", not "is the bearer-token flag set"
    so OAuth2 / OIDC count as configured auth.
    """
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "0.0.0.0",
            "--data-dir", str(tmp_path / "data"),
        ],
    )
    assert result.exit_code != 0
    assert "0.0.0.0" in result.output


def test_main_accepts_non_loopback_with_oidc_auth(tmp_path):
    """Non-loopback bind WITH OIDC configured (no bearer) doesn't
    trigger the refuse-to-bind. We don't actually start the server
    (uvicorn would block); patch `uvicorn.run` to a no-op so the
    click invocation finishes cleanly."""
    from click.testing import CliRunner

    runner = CliRunner()
    with patch(
        "src.runtime.developer_a2a_server.uvicorn.run",
        return_value=None,
    ):
        result = runner.invoke(
            a2a_main,
            [
                "--host", "0.0.0.0",
                "--data-dir", str(tmp_path / "data"),
                "--oidc-discovery-url",
                "https://idp.example.com/.well-known/openid-configuration",
                "--oidc-audience", "foci-developer-test",
            ],
        )
    assert result.exit_code == 0, result.output


def test_main_oauth2_requires_issuer_and_audience(tmp_path):
    """`--oauth2-jwks-url` without `--oauth2-issuer` / `--oauth2-audience`
    is a usage error — without them every JWT validates against the
    empty string."""
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "127.0.0.1",
            "--data-dir", str(tmp_path / "data"),
            "--oauth2-jwks-url", "https://idp.example.com/jwks",
        ],
    )
    assert result.exit_code != 0
    assert "issuer" in result.output.lower() or "audience" in result.output.lower()


def test_main_oauth2_jwks_url_and_path_mutually_exclusive(tmp_path):
    """`--oauth2-jwks-url` + `--oauth2-jwks-path` together ⇒ usage
    error (operator's intent is ambiguous)."""
    from click.testing import CliRunner

    runner = CliRunner()
    fake_jwks = tmp_path / "jwks.json"
    fake_jwks.write_text("{\"keys\": []}")
    result = runner.invoke(
        a2a_main,
        [
            "--host", "127.0.0.1",
            "--data-dir", str(tmp_path / "data"),
            "--oauth2-issuer", "https://idp.example.com/",
            "--oauth2-audience", "foci-developer-test",
            "--oauth2-jwks-url", "https://idp.example.com/jwks",
            "--oauth2-jwks-path", str(fake_jwks),
        ],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()


# ── auth: OAuth2/OIDC additional security tests ─────────────────────────────


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_alg_none_token(tmp_path):
    """A token signed with `alg=none` (no signature) MUST be rejected
    even if it carries valid claims. PyJWT refuses `none` by default,
    but pinning the contract here means a future maintainer who
    widens `algorithms=` accidentally gets a test failure."""
    import jwt as _jwt

    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )

    # PyJWT's `encode(..., algorithm="none")` produces an unsigned
    # token. A naive validator that didn't pin its algorithm
    # whitelist would accept this.
    import time as _time
    now = int(_time.time())
    none_token = _jwt.encode(
        {
            "iss": issuer, "aud": audience,
            "iat": now, "exp": now + 60, "sub": "attacker",
        },
        key="",
        algorithm="none",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {none_token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_unsupported_kty(tmp_path):
    """JWKS containing an `oct` (HMAC) key must be refused at JWK
    ingestion, not silently used to validate. The asymmetric-only
    contract is documented and pinned in the validator."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, _real_jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    # Replace the JWK with an HMAC `oct` key under the same kid the
    # token will reference. PyJWK would build an HMAC key from this
    # if the validator didn't gate on `kty`.
    bogus_jwk = {
        "kty": "oct",
        "kid": "test-key-1",
        "alg": "HS256",
        "k": "c2VjcmV0",  # base64url("secret")
        "use": "sig",
    }
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [bogus_jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )
    # A valid-looking RS256 token whose kid matches the (rejected)
    # JWK's kid — exact kid match is what would normally route the
    # validator to that key.
    token = _make_jwt(
        private_pem=private_pem, issuer=issuer, audience=audience,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_unknown_kid(tmp_path):
    """Token's `kid` doesn't match anything in the JWKS → 401. Pins
    the kid-mismatch error path: a key rotation that removes a kid
    must invalidate tokens still carrying that kid."""
    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair(kid="real-key-123")
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )
    # Token references a different kid than the JWKS publishes.
    token = _make_jwt(
        private_pem=private_pem, issuer=issuer, audience=audience,
        kid="some-other-kid",
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_when_jwks_returns_5xx(tmp_path):
    """JWKS endpoint returns 503 → validator surfaces a 401, not a
    crash. A flaky JWKS endpoint must not let any token through; it
    must reject every request until the keys come back."""
    from starlette.applications import Starlette as _Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from src.runtime._a2a_oauth import OAuth2Config

    private_pem, jwk = _generate_rsa_keypair()
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"

    async def _five_oh_three(request):
        return JSONResponse({"error": "down"}, status_code=503)

    jwks_app = _Starlette(routes=[Route("/jwks", _five_oh_three)])
    idp_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=jwks_app),
        base_url="http://idp.example.com",
    )
    cfg = OAuth2Config(
        issuer=issuer,
        audience=audience,
        jwks_url="http://idp.example.com/jwks",
    )
    dev = _developer_in(tmp_path)
    try:
        app = build_app(
            dev, host="127.0.0.1", port=10001,
            oauth2_config=cfg, oauth_httpx_client=idp_client,
        )
        token = _make_jwt(
            private_pem=private_pem, issuer=issuer, audience=audience,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:10001",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            resp = await client.post(
                "/", json={"jsonrpc": "2.0", "id": 1},
            )
        assert resp.status_code == 401
    finally:
        await idp_client.aclose()


@pytest.mark.asyncio
async def test_oidc_middleware_rejects_when_discovery_missing_jwks_uri(tmp_path):
    """OIDC discovery doc lacking `jwks_uri` → 401. Surfaces a
    misconfigured IdP cleanly instead of crashing the middleware."""
    from starlette.applications import Starlette as _Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from src.runtime._a2a_oauth import OIDCConfig

    private_pem, _jwk = _generate_rsa_keypair()
    audience = "foci-developer-test"

    async def _broken_discovery(request):
        # `issuer` present but `jwks_uri` missing — a real-world
        # mistake (someone hand-rolling the discovery doc).
        return JSONResponse({"issuer": "https://idp.example.com/"})

    idp_app = _Starlette(routes=[Route(
        "/.well-known/openid-configuration", _broken_discovery,
    )])
    idp_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=idp_app),
        base_url="http://idp.example.com",
    )
    cfg = OIDCConfig(
        discovery_url=(
            "http://idp.example.com/.well-known/openid-configuration"
        ),
        audience=audience,
    )
    dev = _developer_in(tmp_path)
    try:
        app = build_app(
            dev, host="127.0.0.1", port=10001,
            oidc_config=cfg, oauth_httpx_client=idp_client,
        )
        # Any token at all — discovery fetch fails before sig check.
        token = _make_jwt(
            private_pem=private_pem,
            issuer="https://idp.example.com/", audience=audience,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:10001",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            resp = await client.post(
                "/", json={"jsonrpc": "2.0", "id": 1},
            )
        assert resp.status_code == 401
    finally:
        await idp_client.aclose()


@pytest.mark.asyncio
async def test_oauth2_middleware_rejects_unset_kid_with_multi_key_jwks(tmp_path):
    """Token has no `kid` and JWKS has 2+ keys → reject. Silently
    picking the first key would let an attacker replay a key that
    has been rotated out but is still listed."""
    from src.runtime._a2a_oauth import OAuth2Config

    # Two keys in the JWKS; sign the token with the first.
    private_pem_a, jwk_a = _generate_rsa_keypair(kid="key-a")
    _, jwk_b = _generate_rsa_keypair(kid="key-b")
    issuer = "https://idp.example.com/"
    audience = "foci-developer-test"
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk_a, jwk_b]}))

    cfg = OAuth2Config(
        issuer=issuer, audience=audience, jwks_path=jwks_file,
    )
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
    )

    # Mint a token with NO `kid` header. Crafted directly via PyJWT
    # so the kid is omitted (`_make_jwt` always sets one).
    import jwt as _jwt
    import time as _time
    now = int(_time.time())
    token = _jwt.encode(
        {
            "iss": issuer, "aud": audience,
            "iat": now, "exp": now + 60, "sub": "test",
        },
        private_pem_a, algorithm="RS256",
        # No kid — the JWKS-pick logic should refuse the multi-key case.
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:10001",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        resp = await client.post("/", json={"jsonrpc": "2.0", "id": 1})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_build_app_lifespan_closes_owned_oauth_client(tmp_path):
    """The lifespan handler must close every httpx client `build_app`
    allocates. Allocates an `oauth_client_owned` (no injected client),
    enters/exits lifespan, asserts `aclose` ran. Otherwise a
    long-running server would leak connection pools across reloads."""
    from src.runtime._a2a_oauth import OAuth2Config

    _, jwk = _generate_rsa_keypair()
    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [jwk]}))

    # Use `jwks_url` (not `jwks_path`) so build_app actually allocates
    # the httpx client we want to verify gets closed. `token_url` is
    # populated so the agent-card oauth2 flow shape is non-empty (the
    # SDK's v0.3 compat layer rejects an empty oauth2_security_scheme).
    cfg = OAuth2Config(
        issuer="https://idp.example.com/",
        audience="foci-developer-test",
        jwks_url="https://idp.example.com/jwks",
        token_url="https://idp.example.com/oauth/token",
    )
    dev = _developer_in(tmp_path)

    # Spy on every httpx client's `aclose` so we can confirm the
    # lifespan handler closes the OAuth client `build_app` allocates.
    # `httpx.ASGITransport` doesn't drive lifespan by default; we
    # invoke the lifespan protocol directly via the ASGI receive/send
    # contract.
    aclose_call_count = [0]
    real_aclose = httpx.AsyncClient.aclose

    async def counting_aclose(self):
        aclose_call_count[0] += 1
        return await real_aclose(self)

    with patch.object(httpx.AsyncClient, "aclose", counting_aclose):
        app = build_app(
            dev, host="127.0.0.1", port=10001, oauth2_config=cfg,
        )
        # Drive Starlette's lifespan startup → shutdown via raw ASGI
        # protocol. Two `receive()` calls feed startup + shutdown
        # events; the matching `send()` calls capture the framework's
        # acknowledgements. This mirrors what uvicorn does in prod.
        events_in: list[dict] = [
            {"type": "lifespan.startup"},
            {"type": "lifespan.shutdown"},
        ]
        events_out: list[dict] = []

        async def receive():
            return events_in.pop(0)

        async def send(msg):
            events_out.append(msg)

        await app(
            {"type": "lifespan", "asgi": {"version": "3.0"}},
            receive,
            send,
        )

    # Lifespan ran the shutdown handler which iterates
    # `owned_httpx_clients` calling `aclose` on each. With OAuth2
    # configured, exactly one client is owned — the JWKS fetcher.
    assert aclose_call_count[0] >= 1, (
        f"lifespan didn't aclose the owned OAuth httpx client "
        f"(saw {aclose_call_count[0]} aclose calls)"
    )
    # Both lifecycle ack messages should have come back from the
    # framework. A regression that crashes the lifespan handler would
    # show up as a missing shutdown.complete or a shutdown.failed.
    out_types = [e["type"] for e in events_out]
    assert "lifespan.startup.complete" in out_types
    assert "lifespan.shutdown.complete" in out_types


def test_main_oauth2_jwks_url_and_oidc_discovery_mutually_exclusive(tmp_path):
    """`--oauth2-jwks-url` + `--oidc-discovery-url` together ⇒ usage
    error — operator's intent is ambiguous (which validator wins?)."""
    from click.testing import CliRunner

    runner = CliRunner()
    result = runner.invoke(
        a2a_main,
        [
            "--host", "127.0.0.1",
            "--data-dir", str(tmp_path / "data"),
            "--oauth2-issuer", "https://idp.example.com/",
            "--oauth2-audience", "foci-developer-test",
            "--oauth2-jwks-url", "https://idp.example.com/jwks",
            "--oidc-discovery-url",
            "https://idp.example.com/.well-known/openid-configuration",
            "--oidc-audience", "foci-developer-test",
        ],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()


def test_agent_card_does_not_advertise_mtls(tmp_path):
    """mTLS is explicitly out of scope for this PR. Pin that the
    agent card never advertises an `mtls` security scheme — a future
    well-meaning addition that wires mTLS into make_agent_card without
    the deployment-shape work would break this test."""
    from src.runtime._a2a_oauth import OAuth2Config, OIDCConfig

    cfg = OAuth2Config(
        issuer="https://idp.example.com/",
        audience="foci-developer-test",
        jwks_path=Path(tmp_path) / "jwks.json",
    )
    cfg2 = OIDCConfig(
        discovery_url=(
            "https://idp.example.com/.well-known/openid-configuration"
        ),
        audience="foci-developer-test",
    )
    for name, kwargs in [
        ("bearer-only", {"require_auth": True}),
        ("oauth2-only", {"oauth2_config": cfg}),
        ("oidc-only", {"oidc_config": cfg2}),
    ]:
        card = make_agent_card("127.0.0.1", 10001, **kwargs)
        for scheme_name, scheme in card.security_schemes.items():
            assert scheme.WhichOneof("scheme") != "mtls_security_scheme", (
                f"agent card under {name!r} advertises mTLS scheme "
                f"{scheme_name!r} but mTLS is out of scope for this PR"
            )


# ── StaticJWKSSource: mtime cache ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_static_jwks_source_caches_until_mtime_changes(tmp_path):
    """`StaticJWKSSource.get_jwks()` previously re-read + re-parsed
    the file on every call. Under load that compounds to a noticeable
    fraction of a thread's time on the same kilobyte. Cache by mtime:
    only re-read when the file actually changed.

    Asserts:
    1. Two consecutive calls do exactly one `read_text`.
    2. After bumping the file's mtime forward, the next call re-reads.
    3. The returned keys reflect the new file contents.
    """
    import os
    from unittest.mock import patch

    from src.runtime._a2a_oauth import StaticJWKSSource

    jwks_file = tmp_path / "jwks.json"
    jwks_file.write_text(json.dumps({"keys": [{"kid": "v1", "kty": "RSA"}]}))

    source = StaticJWKSSource(jwks_file)
    real_read_text = Path.read_text
    with patch.object(
        Path, "read_text", autospec=True, side_effect=real_read_text,
    ) as read_spy:
        first = await source.get_jwks()
        second = await source.get_jwks()
        assert first == [{"kid": "v1", "kty": "RSA"}]
        assert second == [{"kid": "v1", "kty": "RSA"}]
        # Cache hit on the second call — the only way to get there is
        # if the first read populated the cache and the second
        # short-circuited before reading.
        assert read_spy.call_count == 1, (
            f"expected one file read across two calls, "
            f"got {read_spy.call_count}"
        )

        # Rotate: rewrite the file and bump its mtime forward (the
        # rewrite alone bumps mtime in practice but `os.utime` makes
        # the test deterministic regardless of filesystem mtime
        # resolution).
        jwks_file.write_text(json.dumps({"keys": [{"kid": "v2", "kty": "RSA"}]}))
        future = jwks_file.stat().st_mtime + 5
        os.utime(jwks_file, (future, future))

        third = await source.get_jwks()
        assert third == [{"kid": "v2", "kty": "RSA"}]
        # mtime moved → one additional read.
        assert read_spy.call_count == 2, (
            f"expected a fresh read after mtime bump, "
            f"got total {read_spy.call_count}"
        )
