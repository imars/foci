# A2A streaming + long-lived multi-turn Tasks

Status: **Draft for review** (Phase 1 of the bundled refactor — design only,
plus a small protocol stub noted in §6).

Companion to PRs #456 (Developer A2A server) and #457 (A2A client backend).
Bundles **Unlock A** (stream CLI stdout end-to-end as `artifact_update` chunks)
and **Unlock B** (long-lived `execute()` so one A2A Task spans a multi-turn
conversation with `INPUT_REQUIRED` transitions). Both depend on the same
underlying refactor — making the agent's hot path async-friendly — so they're
designed together to avoid a sync compat shim that gets ripped out twice.

## 1. Why bundle

| Unlock | What it needs |
|---|---|
| A — streaming | Backend hot path returns chunks instead of one final string |
| B — long-lived `execute()` | Executor coroutine awaits more messages on a per-Task queue |

Both require an async-friendly `Backend.send`. Done separately, A would either
(a) ship a sync compat shim that B then has to remove, or (b) leave streaming
behind a feature flag while B does the async refactor a second time. One design
pass, four implementation PRs, sync compat preserved for current callers.

## 2. Surface area (verified `grep -rn "\.send(" src/`)

`DeveloperAgent.send` is called from:

| Site | Caller shape | Migration cost |
|---|---|---|
| [src/runtime/developer_a2a_server.py:214](../../src/runtime/developer_a2a_server.py#L214) | `await asyncio.to_thread(developer.send, …)` | Trivial — already async |
| [src/runtime/developer_mcp_server.py:1016](../../src/runtime/developer_mcp_server.py#L1016) | sync `@mcp.tool()` body | Stays sync — see §4.3 |
| [src/runtime/pa_runtime.py:1402](../../src/runtime/pa_runtime.py#L1402) | sync LangGraph node `developer_node` | Stays sync — see §4.3 |
| [src/agents/developer.py:716](../../src/agents/developer.py#L716) | `invoke()` one-shot helper | Keep sync; wrap async core |

Backend implementations of `Backend.send`:

- `ClaudeFamilyBackend.send` → calls `run_argv(argv, stdin)` → `subprocess.run`
  (fully blocking).
- `OpenCodeBackend.send` → stub raising `NotImplementedError`.
- `A2ABackend.send` → `asyncio.run(self._send_async(…))` per turn; already
  iterates `artifact_update` chunks but **aggregates and discards streaming**.

Tests: [tests/test_developer_*.py](../../tests/), [tests/test_a2a_backend.py](../../tests/test_a2a_backend.py),
[tests/test_developer_a2a_server.py](../../tests/test_developer_a2a_server.py).
285+ green on main HEAD `443d689` — verify before designing further.

## 3. Recommended API shape

### 3.1 New primary streaming entry

```python
class DeveloperAgent:
    async def send_stream(
        self, session_id: str, prompt: str,
    ) -> AsyncIterator[Chunk]: ...

    def send(self, session_id: str, prompt: str) -> str:
        # unchanged sync entry — see §3.4
        ...
```

`Chunk` is a tiny dataclass:

```python
@dataclass(frozen=True)
class Chunk:
    text: str
    kind: str = "text"  # future: "tool_use", "status", …
```

**Why iterator over callback** (the brief's two options):
- Composable with `asyncio` primitives (`asyncio.gather`, cancel, race).
- The terminating chunk maps cleanly to `StopAsyncIteration`.
- Callers that want the full string write `"".join(c.text async for c in …)`.
- Callback-based variants invert control: caller has to thread state through
  a closure, and we lose clean cancellation from the consumer side.

**Why `Chunk` over raw `str`**: keeps a hatch open for tool-use streaming /
status events / partial-token coalescing without a renaming churn later. We
deliberately omit a `metadata: dict` field — under `frozen=True` a mutable
default-factory dict is misleading (frozen blocks reassign, not mutation). Add
metadata when a real consumer needs it; don't pre-load surface area.

### 3.2 Backend protocol extension

```python
class Backend(Protocol):
    name: str
    def send(self, session, prompt, run_argv) -> str: ...

    # New (Phase 1):
    def send_stream(
        self, session, prompt, run_argv_stream,
    ) -> AsyncIterator[str]: ...
```

`Backend` is internal-only (callers never instantiate third-party backends —
A2A peers reach us through the *executor*, not as `Backend` instances), so
we're free to extend the Protocol without a deprecation cycle. All three
concrete backends gain `send_stream` in the relevant phase:

- Phase 1: each concrete backend ships a default `send_stream` that yields the
  result of its sync `send` as one chunk. Implemented via a shared free helper
  `default_send_stream(backend, …)` invoked from each backend's
  `send_stream` — Protocols can't carry default impls cleanly, so we don't
  pretend they can.
- Phase 2: `ClaudeFamilyBackend.send_stream` overrides — replaces
  `subprocess.run` with `asyncio.create_subprocess_exec` + line-by-line stdout.
- Phase 4: `A2ABackend.send_stream` overrides — yields each `artifact_update`
  chunk live as it arrives.

**Type lift between agent and backend.** Agent yields `Chunk`; backend yields
`str`. The agent wraps each backend `str` into `Chunk(text=s)` on the way out.
This is the single point where richer chunk kinds (`tool_use`, `status`)
would be detected from the backend wire format and tagged. Today no backend
emits such kinds, so the lift is a one-liner. Backends remain deliberately
chunk-type-agnostic — they speak strings, the agent owns the wire schema.

### 3.3 `run_argv` evolution

Today `run_argv: Callable[[List[str], str], str]` — sync, blocking, returns
the final stdout. For streaming we add a sibling closure:

```python
RunArgvStreamFn = Callable[[List[str], str], AsyncIterator[str]]

async def _run_argv_stream(argv, stdin):
    wrapped = self._sandbox.wrap_argv(argv, cwd=cwd)  # SAME helper as _run
    proc = await asyncio.create_subprocess_exec(
        *wrapped, stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=cwd, env=env,
    )
    proc.stdin.write(stdin.encode()); await proc.stdin.drain()
    proc.stdin.close()
    try:
        async for line in proc.stdout:           # incremental yield
            yield line.decode()
        rc = await asyncio.wait_for(proc.wait(), timeout=self._timeout)
    except asyncio.TimeoutError:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill(); await proc.wait()       # last-resort reap
        raise BackendTimeoutError(binary=argv[0], timeout=self._timeout, …)
    if rc != 0:
        stderr = (await proc.stderr.read()).decode()
        raise BackendCalledProcessError(binary=argv[0], returncode=rc,
                                        stderr=stderr, stdout="", …)
```

Three semantics decisions baked in here:

- **stderr handling**: buffered to process exit, attached to
  `BackendCalledProcessError` on `rc != 0`. Never yielded as chunks. Mirrors
  the current sync behaviour — consumers don't have to learn a new error
  shape, and we don't accidentally interleave stderr noise into the model's
  visible output.
- **Child-process cleanup on timeout**: `asyncio.wait_for` cancels the
  coroutine but doesn't kill the child. We `terminate()` → grace-wait →
  `kill()` to reap explicitly. Without this we'd leak zombies under load.
- **Partial-then-error**: chunks already yielded stay yielded; the iterator
  raises after the last good chunk. Consumer (the A2A executor) emits FAILED
  status — A2A artifacts are append-only, so the partial output stays visible
  to the client and the failure is a clean state transition.

**Sandbox parity invariant**: `_run_argv_stream` (Phase 2) MUST call
`self._sandbox.wrap_argv(...)` and set `FOCI_DEVELOPER_NESTING_DEPTH` via the
same shared helper as `_run`. Factored as a private `_build_run_context()` on
`DeveloperAgent` returning `(wrapped_argv, env)` so streaming and sync share
the wrapping mechanically, not by convention. This is the failure mode that
would silently bypass PA Runtime's sandbox config on streaming turns (§4.3).
The invariant is *asserted* here; **verify with each Sandbox impl during
Phase 2** — argv-shape compatibility is given (both subprocess APIs accept
argv lists), but SIGINT propagation, fd-inheritance, and timeout-induced
kill semantics differ between sync `subprocess.run` and async
`asyncio.create_subprocess_exec` and need per-impl confirmation.

### 3.4 Sync compat

`DeveloperAgent.send` stays sync and stays implementation-equivalent to today
through Phase 5 — same `subprocess.run`, same exceptions, same return shape
for that window. The migration path differs per caller:

- **PA Runtime** migrates to async in **Phase 3** to consume `send_stream`
  for UI streaming (the product feature driving this whole bundle).
  `graph.invoke` → `graph.astream` / `astream_events`; `developer_node`
  becomes `async def`. Other PA Runtime nodes can stay sync — LangGraph
  runs sync nodes in a thread pool — but the developer node has to be
  async to emit chunks.
- **MCP `developer_send` tool** stays sync indefinitely. The MCP wire
  shape doesn't have a clean streaming primitive (progress notifications +
  final result is the closest), and sub-Developers driving each other
  don't need UI-grade streaming — the final string suffices. Sync `send`
  lives on as the MCP tool's adapter.
- **`DeveloperAgent.invoke`** stays sync; it's a one-shot helper used by
  tests and ad-hoc callers, not a hot path.

Phase 6 (drop sync `send`) only becomes scheduleable if MCP gains a
streaming response shape. **Default answer: keep sync `send` indefinitely.**

We deliberately don't implement sync `send` as `asyncio.run(send_stream)` —
`asyncio.run` from inside a running event loop raises, and we don't want to
litter the call graph with "is there a loop already running" checks. The two
entry points stay independent.

## 4. Multi-turn Task lifecycle (Unlock B)

### 4.1 Two patterns coexist

| Pattern | Continuity via | A2A Task lifetime | Use case |
|---|---|---|---|
| **A — current** | `context_id` | one turn per Task | Stateless one-shots, simple peers |
| **B — new** | `task_id` | whole conversation | Negotiation flows, INPUT_REQUIRED-aware peers (LangGraph etc.) |

The brief asks (design Q5): does the new pattern *replace* the current one, or
sit alongside? **Recommendation: alongside, opt-in via the A2A spec's
`AgentExtension` mechanism.**

Dispatch channel: A2A v1's `Message.extensions` (a `repeated string` of URIs).
Clients opt in by including
`"https://foci.dev/a2a/extensions/long-lived/v1"` in their first SendMessage's
`extensions` field. Inspected exactly once when the executor allocates the
Task. Sticky for the Task's lifetime — a follow-up message arriving without
the URI does NOT downgrade an active long-lived Task to one-shot. That keeps
the dispatch deterministic and removes the "what if the client forgot the
flag on turn 3" failure mode.

Advertised on the agent card via `AgentCapabilities.extensions`:

```python
extensions=[
    AgentExtension(
        uri="https://foci.dev/a2a/extensions/long-lived/v1",
        description="Long-lived multi-turn Tasks via INPUT_REQUIRED transitions.",
        required=False,
    ),
],
```

`required=False` is load-bearing: the extension is opt-in, so clients ignoring
it MUST still get a working agent in one-shot mode. `required=True` would
break every existing PR #456 client (which doesn't know about extensions),
and is only appropriate for spec-mandatory extensions a client needs to
support to interact at all.

**Limitation to flag for v2.** `Message.extensions` is `repeated string` —
URIs only, no per-extension params. Today's `long-lived/v1` needs no
configuration, so this is fine. A hypothetical v2 wanting parameters (e.g.
`max_turns`, `idle_timeout`) couldn't ride in `extensions` and would have to
co-locate config in `Message.metadata` keyed by the same URI. Surface kept
out of scope for Phase 5; documenting so a future v2 doesn't relitigate.

Default behaviour (extension absent) is unchanged from PR #456 — every
existing client keeps working with no opt-in. No behaviour change.

### 4.2 Executor shape

```python
async def execute(self, context, event_queue):
    task = new_task_from_user_message(context.message)
    if context.context_id:
        task.context_id = context.context_id
    await event_queue.enqueue_event(task)
    updater = TaskUpdater(event_queue, task.id, task.context_id)

    sid = self.developer.find_or_new(
        task_slug=context.context_id or None,
        session_id=context.task_id,
        cwd=self._default_cwd,
    )
    # Inspected exactly once on the first turn of the Task. Sticky
    # for the Task's lifetime — see §4.1.
    long_lived = LONG_LIVED_EXT_URI in context.message.extensions

    while True:
        prompt = context.get_user_input() or ""
        if not prompt.strip():
            await updater.failed(...); return

        await updater.update_status(TaskState.TASK_STATE_WORKING)

        try:
            async for chunk in self.developer.send_stream(sid, prompt):
                await updater.add_artifact(
                    parts=[Part(text=chunk.text)],
                    name="developer_response",
                    append=True, last_chunk=False,
                )
        except (BackendCalledProcessError, BackendTimeoutError) as e:
            await updater.failed(...); return  # partial chunks stay (§3.3)

        # Terminal artifact frame so the client knows the response is done
        await updater.add_artifact(parts=[], append=True, last_chunk=True)

        if not long_lived:
            await updater.complete()
            return

        # Long-lived: yield to INPUT_REQUIRED, await next message on the
        # SDK's per-Task queue. Concrete mechanism TBC during Phase 5 by
        # reading the a2a-samples LangGraph reference linked in §8.
        await updater.update_status(TaskState.TASK_STATE_INPUT_REQUIRED)
        next_msg = await self._await_next_message(task.id)
        context = self._refresh_context(context, next_msg)
```

`_await_next_message` is the SDK's per-Task input-queue mechanism — concrete
implementation lands in Phase 5 (table in §5). Single source of truth for the
phase number.

### 4.3 PA Runtime boundary

PA Runtime ([src/runtime/pa_runtime.py](../../src/runtime/pa_runtime.py)) and
the A2A server share zero in-process state. Five invariants the streaming
refactor preserves:

1. **Two separate `DeveloperAgent` instances by design.** PA Runtime owns one
   at [pa_runtime.py:145](../../src/runtime/pa_runtime.py#L145) with
   `data_dir="data/developer"`. The A2A server owns its own at
   [developer_a2a_server.py:448](../../src/runtime/developer_a2a_server.py#L448)
   with `data_dir="data/developer-a2a"`. No shared sessions, no shared
   `_session_locks`. Streaming changes do not introduce shared state. (Open
   question — should this stay split, or should A2A peers be able to drive
   PA Runtime's actual brain at scale? Out of scope for this PR; flagged in
   §7 Q4.)

2. **PA Runtime migrates to async in Phase 3.**
   [`graph.invoke` at pa_runtime.py:1686](../../src/runtime/pa_runtime.py#L1686)
   becomes `graph.astream` / `astream_events`; `developer_node` at
   [pa_runtime.py:1347](../../src/runtime/pa_runtime.py#L1347) becomes
   `async def` and consumes `developer.send_stream` chunk-by-chunk to emit
   them onto whatever event channel PR #275's tool-use streaming uses. Other
   PA Runtime nodes can stay sync (LangGraph runs them in a thread pool);
   only the developer node needs to be async to emit chunks. After Phase 3,
   the only sync `send` caller is the MCP `developer_send` tool — see §3.4
   for why that stays sync.

3. **No nested-asyncio risk.** `A2ABackend.send` keeps its `asyncio.run`
   wrapper for sync callers (MCP `developer_send`).
   `A2ABackend.send_stream` is async-native for async callers (the A2A
   executor and, after Phase 3, PA Runtime's `developer_node`). The two
   paths never coexist on one stack: any `async def` caller of
   `developer.send_stream` runs without an enclosing `asyncio.run`, and
   any sync caller of `developer.send` has no enclosing loop. This is
   enforced structurally, not by check.

4. **MCP nesting boundary terminates *peer* streaming, not CLI streaming.**
   When PA Runtime spawns a sub-Developer that drives an A2A peer
   (`developer_spawn(backend='a2a')`), streaming makes it through every
   layer except the innermost MCP RPC: the sub-Developer's own CLI stdout
   streams via `_run_argv_stream` ✓; its `developer_send` MCP tool call to
   drive the A2A peer aggregates the peer's chunks into a final string
   inside `A2ABackend.send` ✗; that string then surfaces in the
   sub-Developer's tool-result stream as a single chunk ✓. So the
   sub-Developer's reasoning around the peer's response is non-streaming,
   but everything wrapping it is. Streaming over the MCP wire would mean
   either progress-notification-per-chunk + final aggregate or a new
   streaming RPC shape — out of scope for this design (see §3.4).

5. **Sandbox + env-var plumbing must be reused.** `_run_argv_stream`
   (Phase 2) MUST share the `_sandbox.wrap_argv(...)` and
   `FOCI_DEVELOPER_NESTING_DEPTH` plumbing with the existing sync `_run`
   through a shared `_build_run_context()` helper (§3.3). If streaming had
   its own copy of the wrapping logic, PA Runtime's sandbox config would
   silently bypass on streaming turns — the most dangerous failure mode in
   this entire refactor. The shared helper makes parity mechanical. Per-
   impl SIGINT/fd/timeout semantics still need confirmation during Phase 2
   (§3.3).

### 4.4 foci Session ↔ A2A Task

Already 1-to-many today (one Session, many Tasks via context_id). After
Phase 5 the same Session may also map 1-to-1 to a single long-lived Task.
**No data-model change required** — `find_or_new(task_slug=context_id)`
already does the right thing in both modes.

## 5. Phasing

Re-ordered from the v1 draft after concluding PA Runtime UI streaming is
essential (not deferrable). CLI streaming becomes the foundational phase
because it's a hard prerequisite for both the PA Runtime UI integration and
the A2A executor's chunk forwarding.

| Phase | Scope | PR shape |
|---|---|---|
| **1 (this doc)** | Design + small protocol stub: add `send_stream` method on `DeveloperAgent` and on `Backend`, with default impls that yield the result of sync `send` as one chunk via a shared `default_send_stream` helper. No callers use it yet — lands the protocol surface so later phases are purely additive. **No behaviour change is the feature.** | One PR — this `.md` + ~50 lines of stub code + 1 fallback test. |
| **2** | `ClaudeFamilyBackend.send_stream` — `_run_argv_stream` with `asyncio.create_subprocess_exec` + line iteration + child-cleanup-on-timeout (§3.3). Real CLI stdout streams end-to-end. Wire test asserts chunks arrive while the CLI is still running (latency-sensitive but the budget is generous). Sandbox parity test: same `_build_run_context()` helper exercised from both sync `_run` and `_run_argv_stream`; per-Sandbox-impl SIGINT/fd/timeout semantics confirmed (§3.3). **Front-loaded** because (a) it's a prerequisite for Phases 3 and 4 (you can't stream tokens you don't have), and (b) it's the riskiest piece — flush issues early. | One PR. |
| **3** | PA Runtime `developer_node` migrates to `async def` and streams chunks through LangGraph (`astream` / `astream_events`) onto the existing tool-use streaming event channel from PR #275. **The product feature this whole bundle is justified by.** Other PA Runtime nodes stay sync — LangGraph thread-pools them. UI surface (whatever consumes the streaming event channel today) gains live Developer progress. | One PR — touches `pa_runtime.py`, the streaming event bus, and the UI consumer. Largest scope of any phase; verify PR #275's bus shape before scoping (see §7 Q1). |
| **4** | `A2ABackend.send_stream` forwards `artifact_update` chunks live. `developer_a2a_server`'s executor calls `send_stream` and emits `add_artifact(append=True)` per chunk. Wire-shape test with a mock peer emitting >1 chunks; assert each surfaces as a distinct `artifact_update` event. Existing `tests/test_developer_a2a_server.py` and `tests/test_a2a_backend.py` must stay green — pre-streaming clients see the same final-string aggregation via sync `send`. | One PR — independent of Phase 3 (different files), could parallelize. |
| **5** | Long-lived A2A executor pattern. `Message.extensions` carries the `https://foci.dev/a2a/extensions/long-lived/v1` URI on opt-in clients (§4.1); inspected once, sticky. Per-Task input queue + `INPUT_REQUIRED` transitions. `AgentExtension` advertised on the agent card with `required=False`. Wire test for a two-turn conversation under one `task_id`. | One PR. |
| **6 (unscheduled)** | Drop sync `send`. After Phase 3 the only remaining sync caller is the MCP `developer_send` tool — sub-Developers driving each other don't need UI-grade streaming, and MCP doesn't have a clean streaming response shape. **Default answer: keep sync `send` indefinitely.** Only on the table if MCP gains streaming or `developer_send` is rebuilt as a different RPC shape. | Not scheduled. |

Phase 1 is the only one that lands without behaviour change. Phases 2-5 each
touch the wire — the test for each phase is a real end-to-end streaming
scenario, not just unit coverage.

## 6. Phase 1 stub (what this PR ships beyond the doc)

```python
# src/agents/developer.py

@dataclass(frozen=True)
class Chunk:
    text: str
    kind: str = "text"


async def default_send_stream(
    backend, session, prompt, run_argv,
) -> AsyncIterator[str]:
    """Phase-1 fallback: run sync `send` on a worker thread, yield the
    full string as one chunk. Each concrete backend's `send_stream`
    delegates here until the relevant phase replaces it (Phase 2 for
    ClaudeFamilyBackend, Phase 4 for A2ABackend)."""
    text = await asyncio.to_thread(backend.send, session, prompt, run_argv)
    yield text


class DeveloperAgent:
    async def send_stream(
        self, session_id: str, prompt: str,
    ) -> AsyncIterator[Chunk]:
        sess = self.get_session(session_id)
        # Re-use the same per-Session lock as sync `send` — concurrent
        # streams against the same id serialise (Claude Code's
        # session-store JSONL is single-writer).
        with self._lock_for(sess.id):
            backend = self._backends[sess.backend]
            run_argv, run_argv_stream = self._build_runners(sess)
            async for s in backend.send_stream(sess, prompt, run_argv_stream):
                yield Chunk(text=s)
            sess.turn_count += 1
            sess.last_used_at = time.time()
            sess._seq = self._turn_seq_counter()
            self._persist(sess)
```

Each concrete backend's Phase-1 `send_stream` is a one-liner delegating to
`default_send_stream`:

```python
class ClaudeFamilyBackend:
    async def send_stream(self, session, prompt, run_argv_stream):
        # Phase 1 fallback. Phase 2 replaces with create_subprocess_exec.
        # `run_argv_stream` is unused at this layer — the fallback calls
        # sync `self.send(...)` which uses the sync `run_argv` it already
        # has via the agent's runner-pair (§3.3).
        async for s in default_send_stream(self, session, prompt, run_argv=...):
            yield s
```

(Note: the `default_send_stream` helper reaches the sync `run_argv` through
the agent's runner-pair construction. The streaming runner is **unused** in
the fallback path — sync `send` doesn't need it. This was a real bug in the
v1 doc that called `_adapt_to_sync(run_argv_stream)` — there's nothing to
adapt; the fallback is sync all the way down.)

Test surface added in Phase 1:
- One test exercising the default fallback (asserts `[c async for c in
  agent.send_stream(...)]` returns the full sync result as one chunk).
- One test asserting the per-Session lock is held across `send_stream` (two
  concurrent streams against the same sid serialise).
- No wire test yet — that arrives with Phase 2.

## 7. Open questions for review

> **Resolved during review** (kept for the decision record):
> - **Dispatch mechanism for long-lived.** Original draft proposed a
>   metadata key or skill ID; A2A v1's proto already exposes
>   `AgentCapabilities.extensions` (`repeated AgentExtension`) and
>   `Message.extensions` (`repeated string`) for exactly this purpose. Use
>   the spec-blessed extension URI mechanism (§4.1) with `required=False`.
>   Per-extension params caveat: can't ride in `Message.extensions`; v2
>   would need `Message.metadata` keyed by URI.
> - **Phasing order.** Original v1 phasing put A2A streaming before CLI
>   streaming. Reordered after concluding PA Runtime UI streaming is
>   essential — CLI streaming is the foundational prerequisite, PA Runtime
>   integration is the product feature, A2A executor and long-lived follow.
>   See §5 for the rephased table.

1. ~~**PR #275's streaming integration surface — does Phase 3 reuse it
   cleanly or refactor it?**~~ **Resolved — see §9.** Bus is reusable
   cleanly with one ~30-line additive helper
   (`_emit_partial_tokens_async`). Phase 3 scope estimate post-spelunk:
   ~100 net lines, no PR #275 design refactor.
2. **Sync compat sunset.** Keep sync `send` indefinitely, or schedule its
   removal? **Lean: keep indefinitely** — after Phase 3 the only sync
   caller is the MCP `developer_send` tool, and the MCP wire doesn't have
   a clean streaming primitive. Phase 6 is a placeholder, not a commitment.
3. **Cancellation interaction.** PR #463 added SSRF redirect-bypass guards;
   PR #458 added cancel-hook plumbing. Streaming + cancel is an obvious
   pairing — should `send_stream` honour `asyncio.CancelledError` and
   propagate to the subprocess (SIGTERM)? **Lean: yes, but defer to a
   separate PR** that lands after Phase 2. The `_run_argv_stream` cleanup
   path (§3.3) already knows how to terminate the child; cancellation just
   wires another trigger into it.
4. **PA Runtime / A2A server `DeveloperAgent` separation — keep split or
   unify at scale?** Today: two separate instances, two persistence dirs,
   no shared state (§4.3 invariant 1). Stays split through Phase 5. At
   hundreds-of-Lokis scale, external A2A peers may need to drive PA
   Runtime's actual brain (not a sidecar Developer). Unifying means
   running the A2A server inside PA Runtime's process and sharing the
   `DeveloperAgent`. **Out of scope for this bundle**; flag for a future
   design pass once the demand surfaces. The key risk to the future
   decision: A2A peers are untrusted by default, PA Runtime's sessions
   are trusted-local — unification needs a per-session trust model.

## 8. References

- [A2A spec — Task lifecycle](https://a2aproject.github.io/A2A/specification/v1.0/#task-lifecycle)
- [A2A v1 proto — `AgentCapabilities.extensions` / `AgentExtension` / `Message.extensions`](https://github.com/a2aproject/A2A/blob/main/specification/grpc/a2a.proto) — the spec slots we use for §4.1's dispatch mechanism
- [a2a-sdk 1.0.2 — `TaskUpdater.add_artifact`](https://a2aproject.github.io/A2A/sdk/python/api/) — `append=True, last_chunk=False`
- [LangGraph currency-conversion sample](https://github.com/a2aproject/a2a-samples/tree/main/samples/python/agents/langgraph/app) — canonical long-lived `execute()` pattern
- PRs in this lineage: #456 (server), #457 (client backend), #458 (cancel hook
  prep), #463 (SSRF hardening), this doc (Phase 1), #471 (Phase 1 stub).

## 9. Phase 3 prerequisite findings — PR #275 streaming bus

Resolves §7 Q1. **The bus is reusable cleanly with one small additive
change. No refactor of PR #275's design required.** Spelunk results,
recorded so Phase 3 can scope from facts:

### 9.1 What PR #275 actually shipped

- A sync helper `RuntimeWrapper._emit_partial_tokens(chunk_iter, *,
  agent, stream_id, chunk_text)` at
  [src/api/runtime_wrapper.py:1115](../../src/api/runtime_wrapper.py#L1115).
  Consumes a **sync** chunk iterator; emits one `partial_message`
  `PipelineEvent` per non-empty chunk (with `stream_id`, ascending
  `seq`, `done=False`); on iterator exhaustion fires a final
  `partial_message(done=True)` plus an atomic `agent_message` with
  `metadata.streamed=True`.
- UI consumer in
  [ui/src/components/PipelineLog.svelte](../../ui/src/components/PipelineLog.svelte)
  coalesces by `stream_id` into one streaming bubble; suppresses the
  atomic `agent_message` from re-render when `metadata.streamed=True`.
- Wired in for `loki_planner` only via a `_stream_fn` closure built in
  `EventEmittingRuntime` and passed into the planner agent
  ([runtime_wrapper.py:3326](../../src/api/runtime_wrapper.py#L3326)).
  Phase 3's `developer_node` integration would be the **second**
  consumer.
- Opt-in flag: `streaming.enabled` in `config/config.yaml`, default
  `false`. Phase 3 needs this on (or its own per-agent override).

### 9.2 The impedance mismatch

- `_emit_partial_tokens` consumes a **sync** iterator.
- `DeveloperAgent.send_stream` returns an `AsyncIterator[Chunk]`.
- Bridging sync→async by reading the async iterator into a queue on a
  worker thread is the wrong shape: we'd lose natural `async for`
  composition and add threading overhead for what's already async.

**Fix**: add a sibling `_emit_partial_tokens_async(async_chunk_iter,
*, agent, stream_id, chunk_text)` (~30 lines) that mirrors the sync
helper but consumes an async iterator. Same wire format
(`partial_message` events, atomic `agent_message`, error semantics)
so the UI side
([PipelineLog.svelte](../../ui/src/components/PipelineLog.svelte))
doesn't change at all. Either add as a fresh method or factor the
per-chunk emission primitive into a shared private helper that both
variants call — implementer's choice; both work.

### 9.3 Cross-layer plumbing for `developer_node`

`_emit_partial_tokens` lives on `RuntimeWrapper` (the API layer).
`developer_node` lives on `PARuntime` (the runtime layer). The
current loki_planner integration solves this by building the
`_stream_fn` closure in `EventEmittingRuntime` (the `RuntimeWrapper`
subclass that extends `PARuntime`) and passing it INTO the agent at
call time.

Phase 3 reuses the same pattern: `EventEmittingRuntime` builds a
`_developer_stream_fn` closure and exposes it on `self` (similar to
`developer_mcp_url` / `developer_mcp_transport`); `PARuntime`'s
`developer_node` reads it via `getattr(self, "_developer_stream_fn",
None)` and calls it with the `developer.send_stream(...)` async
iterator when present. **No PA Runtime API change** beyond the new
attribute.

### 9.4 Chunk-text extractor

The existing helper defaults to
`chunk_text=lambda c: getattr(c, "content", None) or str(c)` — works
for LangChain chunks (`.content`). Our `Chunk` dataclass uses `.text`,
not `.content`. **Phase 3 passes its own extractor**:
`chunk_text=lambda c: c.text`. No change to the helper, no compromise
on `Chunk`'s shape; this is exactly what the kwarg is for.

### 9.5 Phase 3 scope estimate (post-spelunk)

Three concrete changes, all additive:

1. **`runtime_wrapper.py`** — add `_emit_partial_tokens_async`
   (~30 lines). Keep `_emit_partial_tokens` unchanged.
2. **`runtime_wrapper.py`** — `EventEmittingRuntime` builds a
   `_developer_stream_fn` closure (parallel to `_stream_fn` for
   loki_planner) and stashes it on `self`. ~10 lines.
3. **`pa_runtime.py`** — `developer_node` becomes `async def`; reads
   the stream_fn off `self`; consumes `developer.send_stream(...)`
   and passes the async iterator to the stream_fn when present, else
   falls back to sync `send` for back-compat (so disabling
   `streaming.enabled` is a clean kill-switch). LangGraph compile +
   invoke surface flips to `astream` / `astream_events` so async
   nodes can emit. ~50-80 lines.

**Total**: ~100 lines of net change, plus integration tests asserting
`partial_message` events fire per chunk and the atomic
`agent_message` fires at end. **No refactor of PR #275's design**;
the bus is genuinely reusable.

### 9.6 What's still unverified

- The exact LangGraph migration shape (`astream` vs `astream_events`
  vs `ainvoke` with custom event channel). LangGraph supports mixed
  sync/async nodes, so other PA Runtime nodes don't have to migrate
  in lockstep — but the graph compile + invoke surface flip needs a
  short prototype. Cost: a few hours during Phase 3.
- Whether `streaming.enabled=true` has any unintended side effects on
  loki_planner (today's only consumer). Unrelated to Phase 3 scope
  but worth confirming as part of Phase 3's smoke testing.
