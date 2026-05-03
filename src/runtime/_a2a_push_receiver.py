# src/runtime/_a2a_push_receiver.py
"""Client-side push-notification receiver for `A2ABackend`.

Companion to the server-side `SignedPushNotificationSender` (#482).
That PR added the *server* side — Foci's A2A server can deliver task
updates to a client-registered webhook. This module adds the *client*
side: `A2ABackend` registers a webhook with peer servers and
receives the deliveries so a Foci agent can dispatch a peer turn
without blocking its own loop on the SendMessage HTTP connection.

Architecture:

    DeveloperAgent (with A2ABackend)
        ├─ owns one PushReceiver (in-process Starlette app)
        │  ├─ `/_a2a/push/<receiver_id>` (POST)
        │  └─ registry: receiver_id → PushReceptor
        │
        └─ for each turn that uses push mode:
           1. allocate a Receptor + secret
           2. SendMessage(configuration.task_push_notification_config={
                  url=receiver.url + receptor_id,
                  token=secret,
              }) with return_immediately=True
           3. await receptor.wait_for_terminal()
           4. DeleteTaskPushNotificationConfig
           5. receiver.deallocate(receptor_id)

Wire shape on each incoming POST (mirrors `_a2a_push.py`'s sender):

    POST <our-receiver-base>/_a2a/push/<receiver_id>
    Content-Type: application/json
    X-A2A-Notification-Timestamp: <unix-secs>
    X-A2A-Notification-Signature: sha256=<hex HMAC of f"{ts}.{body}">

    {<MessageToDict(StreamResponse)>}

The HMAC secret is per-Receptor — each turn gets a fresh secret so a
compromise of one secret can't be replayed across turns.

`allow_unsigned=False` (default) refuses any POST that lacks the
signature headers OR whose signature doesn't verify. The
`--allow-unsigned-push-receiver` escape hatch is for testing only;
production should never accept unsigned deliveries.

Loopback-only: the receiver binds to 127.0.0.1 by default. External
receivers (operators wanting the receiver on a public URL behind a
load balancer, mTLS, etc.) are out of scope for v1; the design
assumes the peer reaches us via the same trust boundary that already
sandboxes the rest of the Foci runtime.

In-memory only: receivers don't persist across restarts. A Foci
process that crashes mid-turn loses any in-flight push registrations
on the peer side. Persistent receiver state is a follow-up that
needs durable storage.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from src.runtime._a2a_push import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    compute_signature,
)


logger = logging.getLogger(__name__)


#: URL path prefix the receiver mounts deliveries under. The
#: `<receiver_id>` segment is what routes the POST to the right
#: receptor. Lifted to a module constant so the URL is greppable
#: from both the receiver and the backend that registers it.
PUSH_PATH_PREFIX = "/_a2a/push"


#: Replay window for the timestamp header. Reject anything more than
#: this many seconds in the past or future. 300s mirrors the server
#: sender's recommended window — symmetric on both sides so no
#: clock-skew daylight is left for replay attacks.
REPLAY_WINDOW_SECONDS = 300

#: Default maximum number of concurrent in-flight receptors. A backend
#: that leaks `allocate()` calls without matching `deallocate()` would
#: otherwise grow `PushReceiver._receptors` without bound — a slow
#: memory leak under heavy load. Hitting the cap raises
#: `PushReceiverFull` so the leak surfaces as a clean failure rather
#: than OOM. Override at construction time when an operator's
#: workload demands more concurrent turns than this bound covers.
DEFAULT_MAX_RECEPTORS = 1024


# ---------------------------------------------------------------------------
# Receptor — per-turn handle
# ---------------------------------------------------------------------------


@dataclass
class PushReceptor:
    """Per-turn state. The backend allocates one before dispatching
    a SendMessage with push enabled, holds it across the turn, and
    deallocates it after. The receiver app routes incoming pushes
    to the matching receptor by `receiver_id` and verifies the
    signature against `secret`.

    The terminal `Task` event sets `_terminal_event`; the backend
    awaits it via `wait_for_terminal()`. Artifacts arriving via
    `artifact_update` events are appended in order so the final
    response text is the same as what the streaming path would
    have aggregated.
    """

    receiver_id: str
    secret: str
    base_url: str  # e.g. "http://127.0.0.1:12345"
    _terminal_event: asyncio.Event = field(default_factory=asyncio.Event)
    _artifacts: List[str] = field(default_factory=list)
    _terminal_state: Optional[int] = None  # TaskState enum int when terminal
    #: Set on the FIRST `task` event we see — the SDK-allocated A2A
    #: task.id we'll later use for `DeleteTaskPushNotificationConfig`
    #: cleanup.
    observed_task_id: Optional[str] = None

    @property
    def url(self) -> str:
        """Full URL the peer should POST to. Mounted under
        `PUSH_PATH_PREFIX` so a single receiver can multiplex many
        receptors at once.
        """
        return f"{self.base_url}{PUSH_PATH_PREFIX}/{self.receiver_id}"

    async def wait_for_terminal(
        self, *, timeout: float = 600.0,
    ) -> str:
        """Block until a terminal-state push delivery arrives, then
        return the aggregated artifact text (newline-joined, matching
        the streaming path's `"\\n".join(...)` aggregation).

        Raises `asyncio.TimeoutError` if no terminal arrived within
        `timeout` seconds. Default (600s = 10min) is generous —
        Developer turns under a slow LLM can run minutes; we'd rather
        a long turn complete than a short timeout corrupt state.
        """
        await asyncio.wait_for(self._terminal_event.wait(), timeout=timeout)
        return "\n".join(self._artifacts)

    def _record_event(self, payload: Dict[str, Any]) -> None:
        """Internal: ingest one decoded `StreamResponse` payload.

        Called by the receiver Starlette app after HMAC verification.
        Appends artifact text and watches for terminal status; sets
        `_terminal_event` exactly once when a terminal state is seen.

        `StreamResponse` is a oneof: task / message / status_update /
        artifact_update. The body arrives as `MessageToDict` output —
        protobuf field names get translated to lowerCamelCase, so on
        the wire the keys are `task`, `message`, `statusUpdate`,
        `artifactUpdate`. We accept BOTH spellings (snake_case as a
        defensive concession to senders that use
        `preserving_proto_field_name=True`) so the receiver works
        against any conformant peer.

        Late-delivery guard: deliveries arriving after the terminal
        event is already set are dropped silently. Without this, an
        event could race the awaiter — `wait_for_terminal()` does
        `await event.wait(); "\\n".join(self._artifacts)`, and a
        delivery slipping in between those two steps would mutate the
        join string non-deterministically. Also bounds memory: a
        peer that keeps POSTing past terminal can't make
        `self._artifacts` grow without bound.
        """
        if self._terminal_event.is_set():
            return
        task = payload.get("task")
        au = payload.get("artifactUpdate") or payload.get("artifact_update")
        su = payload.get("statusUpdate") or payload.get("status_update")
        if task is not None:
            if self.observed_task_id is None:
                self.observed_task_id = task.get("id")
            for artifact in task.get("artifacts", []):
                for part in artifact.get("parts", []):
                    if "text" in part:
                        self._artifacts.append(part["text"])
            state = (task.get("status") or {}).get("state")
            if _is_terminal_state(state):
                self._terminal_state = state
                self._terminal_event.set()
        elif au is not None:
            artifact = au.get("artifact") or {}
            for part in artifact.get("parts", []):
                if "text" in part:
                    self._artifacts.append(part["text"])
        elif su is not None:
            state = (su.get("status") or {}).get("state")
            if _is_terminal_state(state):
                self._terminal_state = state
                self._terminal_event.set()
        # `message` payloads exist for non-task interactions; the
        # Developer doesn't use them today, so we ignore.


class PushReceiverFull(RuntimeError):
    """Raised by `PushReceiver.allocate` when the in-flight registry
    is at capacity. The cap (`max_receptors`) is documented at
    construction time; callers hitting it should investigate a
    paired-deallocate leak before raising the cap.
    """


def _is_terminal_state(state: Any) -> bool:
    """Return True for any A2A terminal task state (COMPLETED / FAILED
    / CANCELED / REJECTED). Accepts both integer enum and string
    representations because `MessageToDict` may serialise either way
    depending on the proto descriptor settings.

    INPUT_REQUIRED is intentionally NOT terminal — it pauses the task
    pending follow-up. `AUTH_REQUIRED` similarly. Treating them as
    terminal would discard mid-conversation state.
    """
    # JSON form (most common from MessageToDict): the enum string.
    terminal_strings = {
        "TASK_STATE_COMPLETED",
        "TASK_STATE_FAILED",
        "TASK_STATE_CANCELED",
        "TASK_STATE_REJECTED",
    }
    if isinstance(state, str):
        return state in terminal_strings
    # Integer fallback (some serialisers emit the enum's int value).
    # 3=COMPLETED, 4=FAILED, 5=CANCELED, 7=REJECTED in the proto.
    terminal_ints = {3, 4, 5, 7}
    if isinstance(state, int):
        return state in terminal_ints
    return False


# ---------------------------------------------------------------------------
# Receiver — Starlette app + Receptor registry
# ---------------------------------------------------------------------------


class PushReceiver:
    """In-process push-notification receiver.

    One per `DeveloperAgent` (and therefore per A2ABackend that wants
    to use push mode). Owns a Starlette app that POSTs hit, a
    registry of in-flight Receptors keyed by `receiver_id`, and
    optionally a uvicorn server for production binds.

    Two lifecycles:

    1. **Test path** — `app` is mounted under `httpx.ASGITransport`
       in the peer server's push httpx client; no real port. The
       backend constructs the Receiver with an explicit `base_url`
       that the peer's transport recognises, and tests inject the
       receiver's app into the peer's push-httpx-client transport.

    2. **Production path** — `start_real_server()` binds 127.0.0.1:0,
       uvicorn picks a free port, `base_url` is filled from the
       actual bound address. Stop on shutdown via `stop()`.
    """

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        allow_unsigned: bool = False,
        max_receptors: int = DEFAULT_MAX_RECEPTORS,
    ) -> None:
        self._base_url = base_url
        self._allow_unsigned = allow_unsigned
        self._max_receptors = max_receptors
        self._receptors: Dict[str, PushReceptor] = {}
        self._app = self._build_app()
        # Set when start_real_server() is called.
        self._uvicorn_server: Optional[Any] = None
        self._serve_task: Optional[asyncio.Task] = None

    @property
    def app(self) -> Starlette:
        """The Starlette app — exposed so callers can mount it under
        an `httpx.ASGITransport` for in-process testing without
        binding a real port.
        """
        return self._app

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            raise RuntimeError(
                "PushReceiver.base_url is unset — pass `base_url=` at "
                "construction time, or call `start_real_server()` to "
                "bind a real port and discover one."
            )
        return self._base_url

    @property
    def allow_unsigned(self) -> bool:
        return self._allow_unsigned

    def allocate(self, *, secret: str) -> PushReceptor:
        """Allocate a fresh receptor for one turn.

        `secret` is the HMAC secret the peer will sign deliveries
        with — pass it in here so the caller (the backend) controls
        secret generation (typically `secrets.token_urlsafe(32)`).

        Raises `PushReceiverFull` when the in-flight registry is at
        capacity. A correctly-paired allocate/deallocate cycle never
        hits this; the cap exists so a leaking caller surfaces as a
        clean error rather than unbounded memory growth.
        """
        if len(self._receptors) >= self._max_receptors:
            raise PushReceiverFull(
                f"PushReceiver at capacity ({self._max_receptors} "
                f"in-flight receptors). Caller has likely leaked "
                f"allocate() calls without matching deallocate()."
            )
        receiver_id = uuid4().hex
        receptor = PushReceptor(
            receiver_id=receiver_id,
            secret=secret,
            base_url=self.base_url,
        )
        self._receptors[receiver_id] = receptor
        return receptor

    def deallocate(self, receiver_id: str) -> None:
        """Drop a receptor from the registry. Idempotent — calling
        this twice (or against an unknown id) is fine; the cleanup
        path always runs even if registration failed mid-flight.
        """
        self._receptors.pop(receiver_id, None)

    async def start_real_server(
        self, *, host: str = "127.0.0.1", port: int = 0,
    ) -> str:
        """Bind a uvicorn server on `host:port` (port=0 picks a free
        port). Sets `base_url` from the actually-bound address and
        returns it. Caller is responsible for calling `stop()` on
        shutdown.

        Production path. Tests should NOT use this — pass `base_url=`
        at construction and mount `app` under an `httpx.ASGITransport`
        instead.
        """
        # Lazy import: uvicorn is a runtime dep but pulling it into
        # the import chain makes lightweight unit tests pay the cost.
        import uvicorn

        config = uvicorn.Config(
            self._app, host=host, port=port, log_level="warning",
        )
        server = uvicorn.Server(config)
        # `serve()` is a coroutine that runs forever; wrap it in a
        # task and wait for the bound socket to appear so we can read
        # the actual port.
        self._serve_task = asyncio.create_task(server.serve())
        # Spin until uvicorn marks itself started. Timeout is
        # generous; in practice this resolves in <100ms.
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        if not server.started:
            raise RuntimeError("uvicorn server failed to start within 5s")
        # Pull the bound socket out so we can build a base_url.
        # Sentinel-based: the previous shape seeded `bound_port = port`
        # which is 0 in practice, then leaned on `if bound_port:` to
        # exit the outer loop — that conflates "no socket found" with
        # "found port 0," and would silently produce `http://host:0`
        # if the SDK changed shape and `server.servers` was empty.
        # An explicit None sentinel makes the failure mode loud.
        bound_port: Optional[int] = None
        for s in server.servers:
            for sock in s.sockets:
                bound_port = sock.getsockname()[1]
                break
            if bound_port is not None:
                break
        if bound_port is None:
            raise RuntimeError(
                "uvicorn server bound but no listening socket appeared",
            )
        self._uvicorn_server = server
        self._base_url = f"http://{host}:{bound_port}"
        return self._base_url

    async def stop(self) -> None:
        """Shut down the uvicorn server (no-op on the test path)."""
        if self._uvicorn_server is None:
            return
        self._uvicorn_server.should_exit = True
        if self._serve_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._serve_task
        self._uvicorn_server = None
        self._serve_task = None

    # ------------------------------------------------------------------ app
    def _build_app(self) -> Starlette:
        async def handler(request: Request) -> Response:
            return await self._handle_push(request)

        return Starlette(routes=[
            Route(
                f"{PUSH_PATH_PREFIX}/{{receiver_id}}",
                handler,
                methods=["POST"],
            ),
        ])

    async def _handle_push(self, request: Request) -> Response:
        receiver_id = request.path_params.get("receiver_id")
        receptor = self._receptors.get(receiver_id) if receiver_id else None
        if receptor is None:
            # Unknown receiver_id — could be a stale push for a
            # deallocated receptor (turn already returned), or a
            # probing attacker. 404 is the right shape; logging at
            # debug avoids drowning the operator in noise during
            # normal cleanup races.
            logger.debug(
                "Push receiver got POST for unknown receiver_id=%r",
                receiver_id,
            )
            return JSONResponse(
                {"error": "unknown receiver_id"}, status_code=404,
            )

        body = await request.body()

        # HMAC verification. `_allow_unsigned` is the test-only
        # escape hatch. In production any POST without valid
        # signature headers is rejected — accepting unsigned
        # deliveries would let any host that knows the receiver URL
        # poison the conversation with attacker-controlled artifact
        # text.
        if not self._allow_unsigned:
            err = _verify_signature(
                receptor.secret, request.headers, body,
            )
            if err is not None:
                logger.warning(
                    "Push receiver rejected POST for receiver_id=%r: %s",
                    receiver_id, err,
                )
                return JSONResponse(
                    {"error": "signature_invalid", "detail": err},
                    status_code=401,
                )

        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as e:
            logger.warning(
                "Push receiver got non-JSON body for receiver_id=%r: %s",
                receiver_id, e,
            )
            return JSONResponse(
                {"error": "malformed_json"}, status_code=400,
            )

        # Hand off to the receptor; the receptor decides whether
        # this is a terminal-state event and aggregates artifact
        # text. Errors here become 500s — they shouldn't happen
        # under our sender, so logging+status is enough.
        try:
            receptor._record_event(payload)
        except Exception:  # noqa: BLE001 — boundary
            logger.exception(
                "Push receiver crashed while recording event for %r",
                receiver_id,
            )
            return JSONResponse(
                {"error": "internal"}, status_code=500,
            )
        return Response(status_code=202)


def _verify_signature(
    secret: str, headers, body: bytes,
) -> Optional[str]:
    """Verify the HMAC-SHA256 signature + timestamp on an incoming
    push. Returns None on success, error string on failure.

    Mirrors the sender side in `_a2a_push.py` exactly: the signed
    string is `f"{timestamp}.{body}"`, hex HMAC-SHA256 with the
    per-config token as secret, prefixed with `sha256=`. Replay
    bound by `REPLAY_WINDOW_SECONDS` in either direction.
    """
    timestamp = headers.get(TIMESTAMP_HEADER)
    signature = headers.get(SIGNATURE_HEADER)
    if not timestamp or not signature:
        return "missing signature headers"
    # Cap the input width before parsing. `int()` accepts arbitrarily
    # long strings and Python's int parser is O(n^2) on input length;
    # a peer (or attacker probing the receiver) sending a megabyte-
    # long ASCII digit run would burn CPU before we ever got to the
    # cheap replay-window check. 12 chars covers unix epoch through
    # year 33658 — anything wider is a malformed header by definition.
    if len(timestamp) > 12:
        return "malformed timestamp"
    try:
        ts_int = int(timestamp)
    except ValueError:
        return "malformed timestamp"
    delta = abs(time.time() - ts_int)
    if delta > REPLAY_WINDOW_SECONDS:
        return f"timestamp outside replay window ({delta:.0f}s)"
    expected = compute_signature(secret, timestamp, body)
    # Constant-time compare to keep the verification timing-safe —
    # a fast-fail short-circuit on the byte loop would let an
    # observer recover the signature byte-by-byte.
    if not hmac.compare_digest(
        expected.encode("utf-8"), signature.encode("utf-8"),
    ):
        return "signature mismatch"
    return None
