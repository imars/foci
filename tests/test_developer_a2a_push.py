"""Tests for opt-in push notifications on the A2A server.

Push notifications let an A2A client register a webhook up-front;
the agent POSTs `StreamResponse` chunks to that webhook on every
event so the client doesn't have to keep the SendMessage HTTP
connection open for the duration of a (potentially multi-minute)
Developer turn.

Coverage:
- agent card flag flips with `enable_push_notifications=True`;
- `build_app` wires the SDK's push config store + our
  `SignedPushNotificationSender` only when the flag is set;
- HMAC-SHA256 signing of the request body — algorithm pinned via
  `compute_signature`, headers verified end-to-end on a real dispatch;
- per-config token=='' degrades to unsigned (same path, no headers);
- end-to-end JSON-RPC delivery: register a webhook inline on
  SendMessage, run the executor, confirm a fake webhook captured the
  POST and the body decodes to a `StreamResponse` carrying the
  Task / artifact / status update sequence;
- default-off: card has push off AND the SDK's request handler
  rejects `tasks/pushNotificationConfig/*` calls with
  `PushNotificationNotSupportedError`.

We never bind a real port: both the Foci app and the fake webhook
mount under `httpx.ASGITransport`, and the push sender's
`httpx.AsyncClient` uses an `ASGITransport` so its outbound POSTs
land on the fake webhook in-process.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import List
from unittest.mock import patch

import httpx
import pytest
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
)
from a2a.types.a2a_pb2 import (
    StreamResponse,
    TaskPushNotificationConfig,
    TaskState,
)
from google.protobuf.json_format import ParseDict
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route

from src.agents.developer import DeveloperAgent
from src.runtime._a2a_push import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    PushNotificationSSRFError,
    SignedPushNotificationSender,
    compute_signature,
)
from src.runtime._a2a_ssrf_transport import _SSRFGuardedTransport
from src.runtime.developer_a2a_server import build_app, make_agent_card


# ── helpers ─────────────────────────────────────────────────────────────────


def _developer_in(tmp_path) -> DeveloperAgent:
    return DeveloperAgent(data_dir=tmp_path / "data" / "developer-a2a")


class _FakeWebhook:
    """Records every POST it receives so tests can introspect what the
    push sender actually delivered. Mounted via `httpx.ASGITransport`,
    so no port is bound.
    """

    def __init__(self, status_code: int = 200) -> None:
        self.requests: List[dict] = []
        self.status_code = status_code

    def app(self) -> Starlette:
        async def hook(request) -> Response:
            body = await request.body()
            self.requests.append({
                "headers": {k: v for k, v in request.headers.items()},
                "body": body,
            })
            return Response(status_code=self.status_code)

        return Starlette(routes=[
            Route("/hook", hook, methods=["POST"]),
        ])


def _send_message_jsonrpc_payload(
    *,
    request_id: str = "rpc-1",
    text: str = "hi",
    task_id: str = "",
    context_id: str = "",
    message_id: str = "msg-1",
    push_url: str | None = None,
    push_token: str = "",
    push_id: str = "cfg-1",
) -> dict:
    """Build the JSON-RPC body for a `SendMessage` call. Keys are the
    camelCase form `MessageToDict` produces (which is what the SDK's
    `ParseDict` accepts on the way back in).

    `messageId` is required by the SDK's request validation; tests
    that don't care about its value get a stable default so failures
    surface as actual delivery issues, not validation noise.
    """
    msg_dict: dict = {
        "messageId": message_id,
        "role": "ROLE_USER",
        "parts": [{"text": text}],
    }
    if task_id:
        msg_dict["taskId"] = task_id
    if context_id:
        msg_dict["contextId"] = context_id
    params: dict = {"message": msg_dict}
    if push_url:
        params["configuration"] = {
            "taskPushNotificationConfig": {
                "id": push_id,
                "url": push_url,
                "token": push_token,
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "SendMessage",
        "params": params,
    }


# ── card shape ──────────────────────────────────────────────────────────────


def test_agent_card_advertises_push_notifications_when_enabled():
    card = make_agent_card("127.0.0.1", 10001, push_notifications=True)
    assert card.capabilities.push_notifications is True


def test_agent_card_push_notifications_default_off():
    card = make_agent_card("127.0.0.1", 10001)
    assert card.capabilities.push_notifications is False


# ── build_app wiring ────────────────────────────────────────────────────────


def test_build_app_with_push_enabled_wires_store_and_sender(tmp_path):
    """When the flag flips on, the SDK's request handler MUST be
    constructed with a non-None config store + sender — otherwise the
    `tasks/pushNotificationConfig/*` JSON-RPC methods would advertise
    via the card but reject every call with
    `PushNotificationNotSupportedError` (the SDK gates them on
    `_push_config_store is not None`).
    """
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001,
        enable_push_notifications=True,
    )
    # `DefaultRequestHandler` stores them on private attrs; we inspect
    # via app.routes' endpoint to confirm they made it through. The
    # JSON-RPC dispatcher holds a reference to the handler.
    handler = _extract_request_handler(app)
    assert isinstance(
        handler._push_config_store, InMemoryPushNotificationConfigStore,
    )
    assert isinstance(handler._push_sender, SignedPushNotificationSender)


def test_build_app_with_push_disabled_skips_wiring(tmp_path):
    """Default flow: no store, no sender. Confirms the request
    handler's push attrs are None so the SDK rejects push CRUD calls."""
    dev = _developer_in(tmp_path)
    app = build_app(dev, host="127.0.0.1", port=10001)
    handler = _extract_request_handler(app)
    assert handler._push_config_store is None
    assert handler._push_sender is None


def _extract_request_handler(app: Starlette):
    """Pull the `DefaultRequestHandler` instance back out of the
    Starlette app via the JSON-RPC route's bound dispatcher. Test-only;
    relies on the SDK's `JsonRpcDispatcher.request_handler` attribute
    name (stable across 1.0 minor versions)."""
    for route in app.routes:
        endpoint = getattr(route, "endpoint", None)
        if endpoint is None:
            continue
        # `endpoint` is `dispatcher.handle_requests`; the dispatcher
        # is the bound `__self__`.
        dispatcher = getattr(endpoint, "__self__", None)
        if dispatcher is None:
            continue
        handler = getattr(dispatcher, "request_handler", None)
        if handler is not None:
            return handler
    raise AssertionError("could not locate request handler in app routes")


#: A2A protocol version header; the SDK's `validate_version` decorator
#: rejects every JSON-RPC call without it. Default-1.0 keeps tests
#: aligned with what a real client would send.
_A2A_HEADERS = {"A2A-Version": "1.0"}


# ── HMAC signing primitives ─────────────────────────────────────────────────


def test_compute_signature_pins_algorithm():
    """Pin the byte-for-byte algorithm so a future refactor that
    changes (e.g.) the separator silently breaks every receiver. The
    signed string is `f"{timestamp}.{body}"` — pinned to match
    Stripe-style replay-resistance."""
    secret = "shh"
    timestamp = "1700000000"
    body = b'{"a":1}'
    expected = "sha256=" + hmac.new(
        secret.encode(),
        timestamp.encode() + b"." + body,
        hashlib.sha256,
    ).hexdigest()
    assert compute_signature(secret, timestamp, body) == expected


@pytest.mark.asyncio
async def test_signed_sender_emits_signature_and_timestamp_headers():
    """End-to-end sender test: with a token, the dispatched POST
    carries both `X-A2A-Notification-Signature` and
    `X-A2A-Notification-Timestamp` headers, and the signature
    verifies against the recomputed HMAC of the actual request body."""
    captured: dict = {}

    async def hook(request) -> Response:
        captured["headers"] = {k: v for k, v in request.headers.items()}
        captured["body"] = await request.body()
        return Response(status_code=200)

    fake = Starlette(routes=[Route("/hook", hook, methods=["POST"])])
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake),
        base_url="http://webhook.test",
    )
    try:
        store = InMemoryPushNotificationConfigStore()
        # `allow_local=True` so the SSRF guard accepts the
        # `webhook.test` host (which doesn't resolve under the test
        # harness). The signing path is what we're exercising here;
        # SSRF rejection has dedicated tests below.
        sender = SignedPushNotificationSender(
            httpx_client=push_client, config_store=store,
            allow_local=True,
        )
        # Build a `Task` event the SDK would normally emit.
        from a2a.types.a2a_pb2 import Task as A2ATask
        evt = A2ATask()
        evt.id = "task-A"
        evt.context_id = "ctx-A"
        evt.status.state = TaskState.TASK_STATE_COMPLETED

        cfg = TaskPushNotificationConfig(
            url="http://webhook.test/hook",
            token="my-secret",
            id="cfg-1",
            task_id="task-A",
        )
        ok = await sender._dispatch_notification(evt, cfg, "task-A")
        assert ok, "dispatch failed unexpectedly"
    finally:
        await push_client.aclose()

    assert SIGNATURE_HEADER.lower() in captured["headers"]
    assert TIMESTAMP_HEADER.lower() in captured["headers"]
    sig = captured["headers"][SIGNATURE_HEADER.lower()]
    ts = captured["headers"][TIMESTAMP_HEADER.lower()]
    assert sig == compute_signature("my-secret", ts, captured["body"])
    # Body decodes back to a StreamResponse carrying our task.
    parsed = ParseDict(json.loads(captured["body"]), StreamResponse())
    assert parsed.task.id == "task-A"
    assert parsed.task.status.state == TaskState.TASK_STATE_COMPLETED


@pytest.mark.asyncio
async def test_signed_sender_no_token_dispatches_unsigned():
    """A config without a token still dispatches (the SDK has no
    requirement that signing be present), but the signature headers
    MUST NOT appear — receivers must not get a falsy/empty signature
    that they might accept by mistake."""
    captured: dict = {}

    async def hook(request) -> Response:
        captured["headers"] = {k: v for k, v in request.headers.items()}
        return Response(status_code=200)

    fake = Starlette(routes=[Route("/hook", hook, methods=["POST"])])
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake),
        base_url="http://webhook.test",
    )
    try:
        sender = SignedPushNotificationSender(
            httpx_client=push_client,
            config_store=InMemoryPushNotificationConfigStore(),
            allow_local=True,
        )
        from a2a.types.a2a_pb2 import Task as A2ATask
        evt = A2ATask()
        evt.id = "task-noauth"
        evt.status.state = TaskState.TASK_STATE_COMPLETED
        cfg = TaskPushNotificationConfig(
            url="http://webhook.test/hook",
            token="",  # no signing
            id="cfg-1",
            task_id="task-noauth",
        )
        ok = await sender._dispatch_notification(evt, cfg, "task-noauth")
        assert ok
    finally:
        await push_client.aclose()

    headers = captured["headers"]
    assert SIGNATURE_HEADER.lower() not in headers
    assert TIMESTAMP_HEADER.lower() not in headers


# ── End-to-end JSON-RPC delivery ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_push_notification_delivered_on_task_completion(tmp_path):
    """The full flow: a JSON-RPC SendMessage with an inline
    `taskPushNotificationConfig` registers a webhook before the
    executor runs; as the executor emits Task / artifact / status
    events, the SDK's push callback fires and the
    SignedPushNotificationSender POSTs each one to our fake webhook.

    Asserts: the webhook receives at least one POST whose body
    decodes to a `StreamResponse` carrying the Task with
    `status.state=COMPLETED`.
    """
    fake = _FakeWebhook()
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake.app()),
        base_url="http://webhook.test",
    )

    dev = _developer_in(tmp_path)

    # Patch send_stream the same way the existing tests do.
    async def fake_stream(sid, prompt):
        from src.agents.developer import Chunk
        yield Chunk(text="hello reply")

    try:
        with patch.object(dev, "send_stream", side_effect=fake_stream):
            app = build_app(
                dev, host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )
            payload = _send_message_jsonrpc_payload(
                text="hi",
                context_id="ctx-push-1",
                push_url="http://webhook.test/hook",
                push_token="webhook-secret",
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://server",
            ) as client:
                resp = await client.post("/", json=payload, headers=_A2A_HEADERS)
            assert resp.status_code == 200, resp.text
            # The JSON-RPC response carries the final Task; confirm no
            # error path before we assert on push deliveries.
            body = resp.json()
            assert "error" not in body, body
    finally:
        await push_client.aclose()

    # At least one delivery, and at least one of those decodes to a
    # StreamResponse carrying a Task in COMPLETED state.
    assert fake.requests, "fake webhook received zero POSTs"
    completed_seen = False
    for req in fake.requests:
        sr = ParseDict(json.loads(req["body"]), StreamResponse())
        # `oneof` payload: task / message / status_update / artifact_update.
        which = sr.WhichOneof("payload")
        if which == "task" and sr.task.status.state == TaskState.TASK_STATE_COMPLETED:
            completed_seen = True
        elif which == "status_update" and sr.status_update.status.state == TaskState.TASK_STATE_COMPLETED:
            completed_seen = True
    assert completed_seen, (
        f"no COMPLETED notification delivered; got "
        f"{[ParseDict(json.loads(r['body']), StreamResponse()).WhichOneof('payload') for r in fake.requests]}"
    )

    # Every signed POST must verify against the registered token.
    for req in fake.requests:
        sig = req["headers"].get(SIGNATURE_HEADER.lower())
        ts = req["headers"].get(TIMESTAMP_HEADER.lower())
        assert sig and ts, f"missing signature headers on POST: {req['headers']}"
        assert sig == compute_signature("webhook-secret", ts, req["body"]), (
            "signature didn't verify — receiver would reject"
        )


@pytest.mark.asyncio
async def test_push_notification_delivered_on_failure(tmp_path):
    """Backend failure → executor emits FAILED status → webhook sees it.
    Mirrors the COMPLETED test but asserts the terminal status is
    FAILED, so push subscribers can react to errors without polling."""
    fake = _FakeWebhook()
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake.app()),
        base_url="http://webhook.test",
    )

    dev = _developer_in(tmp_path)

    async def boom_stream(sid, prompt):
        from src.agents.developer import BackendCalledProcessError
        raise BackendCalledProcessError(
            binary="claude", returncode=2, stderr="oops",
            stdout="", session_id=sid,
        )
        yield  # unreachable; makes this an async generator

    try:
        with patch.object(dev, "send_stream", side_effect=boom_stream):
            app = build_app(
                dev, host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )
            payload = _send_message_jsonrpc_payload(
                text="boom",
                context_id="ctx-push-fail",
                push_url="http://webhook.test/hook",
                push_token="t",
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://server",
            ) as client:
                resp = await client.post("/", json=payload, headers=_A2A_HEADERS)
            assert resp.status_code == 200, resp.text
    finally:
        await push_client.aclose()

    failed_seen = False
    for req in fake.requests:
        sr = ParseDict(json.loads(req["body"]), StreamResponse())
        which = sr.WhichOneof("payload")
        if which == "task" and sr.task.status.state == TaskState.TASK_STATE_FAILED:
            failed_seen = True
        elif which == "status_update" and sr.status_update.status.state == TaskState.TASK_STATE_FAILED:
            failed_seen = True
    assert failed_seen, "FAILED state never reached the webhook"


# ── Disabled flag: capability off + CRUD rejected ───────────────────────────


@pytest.mark.asyncio
async def test_push_disabled_means_capability_off_and_crud_rejected(tmp_path):
    """The default-off path. Two things to lock in:
    (1) the agent card JSON serialised by the SDK reports
        pushNotifications=false,
    (2) calling `CreateTaskPushNotificationConfig` over JSON-RPC
        returns a structured error (the SDK raises
        `PushNotificationNotSupportedError` from the `@validate`
        decorator, which the dispatcher serialises to the standard
        A2A error envelope).
    """
    dev = _developer_in(tmp_path)
    app = build_app(dev, host="127.0.0.1", port=10001)  # default off
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://server",
    ) as client:
        # 1) agent card has push off
        card_resp = await client.get("/.well-known/agent-card.json")
        assert card_resp.status_code == 200
        # protobuf JSON serialisation skips false default booleans, so
        # `pushNotifications` is either absent or explicitly false —
        # both mean off. Anything else (e.g. `true`) is a regression.
        caps = card_resp.json().get("capabilities", {})
        assert caps.get("pushNotifications", False) is False

        # 2) CreateTaskPushNotificationConfig is rejected
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": "x",
            "method": "CreateTaskPushNotificationConfig",
            "params": {
                "task_id": "anything",
                "url": "http://webhook.test/hook",
                "token": "t",
                "id": "cfg",
            },
        }
        resp = await client.post("/", json=rpc_payload, headers=_A2A_HEADERS)
    body = resp.json()
    assert "error" in body, (
        f"expected JSON-RPC error envelope, got {body}"
    )
    # The SDK's PushNotificationNotSupportedError surfaces with a
    # specific error code (see a2a.types.a2a_pb2 error codes); we
    # check the message contains the spec keyword "push" to stay
    # version-resilient. Accept either the SDK's "Push notifications
    # are not supported by the agent" wording or its constant.
    msg = (body["error"].get("message") or "").lower()
    assert "push" in msg, body


# ── SSRF defense ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_signed_sender_refuses_loopback_url_by_default():
    """Default `allow_local=False` MUST refuse a loopback webhook URL
    inline (before any connect attempt). The dispatch returns False
    so the SDK's caller treats it as a delivery failure, and a
    WARNING log line names the URL — operators can spot misconfigured
    or adversarial registrations without grovelling through transport
    exceptions.

    Loopback is a stand-in for the broader SSRF surface
    (RFC1918, link-local, cloud-metadata `169.254.169.254`) — they
    all flow through the same `_is_local_or_private` gate in
    `_ssrf.py`, so verifying loopback rejection covers the rest.
    """
    # Use a recording httpx client so we can ALSO assert the POST
    # never went out — a passing SSRF check would let the request
    # through and fail loudly here.
    posted: list = []

    async def hook(request) -> Response:
        posted.append(request.url)
        return Response(status_code=200)

    fake = Starlette(routes=[Route("/hook", hook, methods=["POST"])])
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake),
        base_url="http://127.0.0.1",
    )
    try:
        sender = SignedPushNotificationSender(
            httpx_client=client,
            config_store=InMemoryPushNotificationConfigStore(),
            # default allow_local=False
        )
        from a2a.types.a2a_pb2 import Task as A2ATask
        evt = A2ATask()
        evt.id = "task-loopback"
        evt.status.state = TaskState.TASK_STATE_COMPLETED
        cfg = TaskPushNotificationConfig(
            url="http://127.0.0.1:1/hook",
            token="secret",
            id="cfg-loop",
            task_id="task-loopback",
        )
        ok = await sender._dispatch_notification(evt, cfg, "task-loopback")
    finally:
        await client.aclose()

    assert ok is False, (
        "loopback URL must be refused under default allow_local=False"
    )
    assert posted == [], (
        f"refused dispatch must not POST anywhere; saw {posted}"
    )


@pytest.mark.asyncio
async def test_signed_sender_allow_local_permits_loopback_url():
    """`allow_local=True` (set via `--allow-local-push-webhooks`)
    relaxes the SSRF check so local-development webhooks against
    `localhost:port` work. Pin the override is honored — without
    this test, the default-deny behavior could silently break local
    iteration."""
    captured: dict = {}

    async def hook(request) -> Response:
        captured["body"] = await request.body()
        return Response(status_code=200)

    fake = Starlette(routes=[Route("/hook", hook, methods=["POST"])])
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fake),
        base_url="http://127.0.0.1",
    )
    try:
        sender = SignedPushNotificationSender(
            httpx_client=client,
            config_store=InMemoryPushNotificationConfigStore(),
            allow_local=True,
        )
        from a2a.types.a2a_pb2 import Task as A2ATask
        evt = A2ATask()
        evt.id = "task-localdev"
        evt.status.state = TaskState.TASK_STATE_COMPLETED
        cfg = TaskPushNotificationConfig(
            url="http://127.0.0.1/hook",
            token="secret",
            id="cfg-local",
            task_id="task-localdev",
        )
        ok = await sender._dispatch_notification(evt, cfg, "task-localdev")
    finally:
        await client.aclose()

    assert ok is True
    assert "body" in captured, "allow_local=True should let the POST through"


@pytest.mark.asyncio
async def test_signed_sender_refuses_cloud_metadata_url_by_default():
    """The cloud-metadata IP (169.254.169.254) is the canonical SSRF
    target — link-local, returns instance credentials on AWS/GCP/Azure.
    Pin it as a separate test so a future refactor that breaks
    `_is_local_or_private`'s link-local handling fails loudly here
    rather than just in the loopback test."""
    client = httpx.AsyncClient()
    try:
        sender = SignedPushNotificationSender(
            httpx_client=client,
            config_store=InMemoryPushNotificationConfigStore(),
        )
        from a2a.types.a2a_pb2 import Task as A2ATask
        evt = A2ATask()
        evt.id = "task-imds"
        cfg = TaskPushNotificationConfig(
            url="http://169.254.169.254/computeMetadata/v1/",
            token="secret",
            id="cfg-imds",
            task_id="task-imds",
        )
        ok = await sender._dispatch_notification(evt, cfg, "task-imds")
    finally:
        await client.aclose()

    assert ok is False, "cloud-metadata IP must be refused"


@pytest.mark.asyncio
async def test_ssrf_transport_wraps_production_push_client(tmp_path):
    """Production path (`push_httpx_client=None`): `build_app` MUST
    construct an httpx client whose transport is `_SSRFGuardedTransport`
    — that's the DNS-rebind defense layer. Without it, a host that
    passes the in-line SSRF check could rebind DNS to a private IP
    between the check and the connect, slipping past the inline gate.
    Test path (injected client): the wrap is skipped (asserted in the
    existing tests by their use of an injected client).
    """
    dev = _developer_in(tmp_path)
    app = build_app(
        dev, host="127.0.0.1", port=10001,
        enable_push_notifications=True,
        # push_httpx_client=None ⇒ production allocation path
    )
    handler = _extract_request_handler(app)
    sender = handler._push_sender
    assert sender is not None
    transport = sender._client._transport
    assert isinstance(transport, _SSRFGuardedTransport), (
        f"production push client must wrap transport with "
        f"_SSRFGuardedTransport; got {type(transport).__name__}"
    )
