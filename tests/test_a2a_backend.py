"""Tests for A2ABackend — A2A-protocol peer as a Developer backend.

Two layers:

- **Unit / contract**: A2ABackend is registered via
  `DeveloperAgent.register_backend`, plumbed through
  `DeveloperAgent.send`, and caches `context_id` per session so
  subsequent turns ride the same A2A conversation handle. We patch
  HTTP at the `httpx.AsyncClient`-construction boundary; A2A protocol
  decoding stays exercised by passing real protobuf objects through.
  Note: `task_id` is NOT cached — each turn is a fresh A2A Task
  (see module docstring on `a2a_backend.py`).

- **End-to-end**: spin up PR A's server (DeveloperAgentExecutor +
  Starlette app) in-process via `httpx.ASGITransport`. Drive the
  *server-side* DeveloperAgent's `send` with a stub so we don't need
  a real claude CLI. The *client-side* DeveloperAgent dispatches via
  A2ABackend over the ASGI transport, the server's executor runs
  against the stubbed agent, the response artifact comes back. This
  is the deferred test from PR A's plan.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from pathlib import Path
from typing import List
from unittest.mock import patch

import httpx
import pytest

from src.agents.a2a_backend import (
    A2ABackend,
    A2ABackendError,
    _SSRFGuardedTransport,
)
from src.agents.developer import Chunk, DeveloperAgent
from src.runtime.developer_a2a_server import build_app


def _patch_server_send_stream(
    server_dev, *, side_effect=None, return_value=None,
):
    """Adapt the e2e tests' previous `patch.object(server_dev, "send",
    ...)` shape to Phase 4's `send_stream` (async iterator) by yielding
    one Chunk per call carrying the side_effect/return_value text.

    The end-to-end tests stub the server-side Developer so the test
    doesn't need a real claude CLI; before Phase 4 they patched the
    sync `send`, but the executor now consumes `send_stream`.
    """
    if (side_effect is None) == (return_value is None):
        raise ValueError(
            "_patch_server_send_stream takes exactly one of "
            "side_effect or return_value"
        )

    if side_effect is not None:
        async def fake_stream(sid, prompt):
            text = side_effect(sid, prompt)
            yield Chunk(text=text)
    else:
        async def fake_stream(sid, prompt):
            yield Chunk(text=return_value)

    return patch.object(server_dev, "send_stream", side_effect=fake_stream)


# ── helpers ─────────────────────────────────────────────────────────────────


def _client_dev(tmp_path: Path) -> DeveloperAgent:
    """A DeveloperAgent whose only registered backend is the A2ABackend
    under test. No CLI fallback — every send must hit the A2A peer."""
    return DeveloperAgent(data_dir=tmp_path / "client")


def _server_dev(tmp_path: Path) -> DeveloperAgent:
    """The server-side DeveloperAgent that PR A's executor wraps. Tests
    patch its `send` to canned responses so no claude CLI is spawned."""
    return DeveloperAgent(data_dir=tmp_path / "server")


# ── unit: A2ABackend integrates as a Backend through register_backend ──


def test_register_backend_makes_send_routable(tmp_path):
    """Smoke: registering an A2ABackend lets `new_session(backend=…)`
    pick it up via its `name`. We don't drive HTTP here — the test is
    "the protocol shape lines up so the agent dispatches without
    raising before reaching the network call"."""
    dev = _client_dev(tmp_path)
    backend = A2ABackend(
        name="a2a:test", base_url="http://127.0.0.1:9", auth_header=None,
    )
    dev.register_backend(backend)

    sid = dev.new_session(backend="a2a:test", task_slug="unit-test")
    sess = dev.get_session(sid)
    assert sess.backend == "a2a:test"
    # Reaches httpx — but no server is listening on port 9, so the
    # backend should raise an A2ABackendError or a transport-level
    # exception (httpx.ConnectError). Both are acceptable; we just
    # verify dispatch is wired.
    with pytest.raises(Exception):
        dev.send(sid, "hello")


def test_a2a_backend_persists_context_id_across_turns(tmp_path, monkeypatch):
    """The backend caches `context_id` per Session.id (seeded from
    `task_slug` on the first turn, refreshed from the remote's
    response) so subsequent turns ride the same A2A conversation
    handle. It does NOT cache or reuse `task_id` — each turn is a
    fresh A2A Task by design (see module docstring)."""
    dev = _client_dev(tmp_path)
    backend = A2ABackend(
        name="a2a:test", base_url="http://127.0.0.1:9",
    )
    dev.register_backend(backend)

    # Stub `_send_async` so we observe the messages the backend
    # *would* send — without engaging real HTTP. Updates the
    # context-id cache the way the real path would.
    sent_messages: List[dict] = []

    async def fake_send_async(session, prompt):
        attached_cid = (
            backend._context_ids.get(session.id) or session.task_slug or ""
        )
        sent_messages.append({
            "prompt": prompt,
            "context_id": attached_cid,
        })
        # Mimic the remote settling on a context_id (it can echo the
        # client's hint or rewrite it; either way we adopt it).
        backend._context_ids[session.id] = (
            session.task_slug or "remote-allocated-ctx"
        )
        return f"reply-to-{prompt!r}"

    monkeypatch.setattr(backend, "_send_async", fake_send_async)

    sid = dev.new_session(backend="a2a:test", task_slug="multi-turn")
    out1 = dev.send(sid, "first")
    out2 = dev.send(sid, "second")

    assert out1 == "reply-to-'first'"
    assert out2 == "reply-to-'second'"
    # First turn seeds context_id from the foci task_slug.
    assert sent_messages[0]["context_id"] == "multi-turn"
    # Second turn carries the remote-confirmed context_id (same
    # value here — the stub kept what the client sent — but the
    # mechanism is "read from cache, populated by prior response").
    assert sent_messages[1]["context_id"] == "multi-turn"


# ── unit: bearer-token plumbing ────────────────────────────────────────────


def test_auth_header_added_to_authorization_header(tmp_path, monkeypatch):
    """When `auth_header=` is set, the per-turn AsyncClient is
    constructed with the Authorization header. We verify by capturing
    `httpx.AsyncClient` construction kwargs."""
    captured_kwargs: List[dict] = []

    real_async_client = httpx.AsyncClient

    def capture_init(*args, **kwargs):
        captured_kwargs.append(kwargs)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", capture_init)

    backend = A2ABackend(
        name="a2a:auth",
        base_url="http://127.0.0.1:9",
        auth_header="Bearer my-token",
    )
    dev = _client_dev(tmp_path)
    dev.register_backend(backend)
    sid = dev.new_session(backend="a2a:auth", task_slug="auth-test")
    # We don't care that the call fails — we want to see what headers
    # the backend tried to send.
    with pytest.raises(Exception):
        dev.send(sid, "ping")

    assert captured_kwargs, "httpx.AsyncClient was never constructed"
    headers = captured_kwargs[0].get("headers")
    assert headers == {"Authorization": "Bearer my-token"}


# ── end-to-end: A2ABackend ↔ PR A's server (deferred test from PR A) ────


def test_a2a_backend_drives_pr_a_server_end_to_end(tmp_path):
    """A2ABackend → PR A's Starlette app (in-process via ASGI transport)
    → DeveloperAgentExecutor → server-side DeveloperAgent (with `send`
    stubbed to skip CLI). This proves the protocol bridge is correct
    in both directions: the request reaches the executor, the
    executor's TaskUpdater output flows back as a Task whose artifact
    text equals the server agent's reply.

    Multi-turn: the second send reuses the A2A task allocated by the
    first response, so the server-side foci Session sees both prompts
    (turn_count goes from 0 → 1 → 2)."""
    server_dev = _server_dev(tmp_path)
    server_send_calls: List[tuple[str, str]] = []

    def server_fake_send(sid: str, prompt: str) -> str:
        server_send_calls.append((sid, prompt))
        return f"server reply #{len(server_send_calls)} to: {prompt}"

    with _patch_server_send_stream(server_dev, side_effect=server_fake_send):
        # PR A's app, mounted on an ASGI transport — no real port.
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)

        backend = A2ABackend(
            name="a2a:e2e",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            # PR-#460 SSRF tightening: per-request hook re-runs the
            # spawn-time guard, so loopback URLs need the explicit
            # allow_local opt-in even though the test transport never
            # touches the network. Mirrors what
            # `developer_spawn(allow_local=True)` would forward.
            allow_local=True,
        )
        client_dev = _client_dev(tmp_path)
        client_dev.register_backend(backend)

        sid = client_dev.new_session(backend="a2a:e2e", task_slug="e2e-multi")
        out1 = client_dev.send(sid, "first turn")
        out2 = client_dev.send(sid, "second turn")

    # Both server-side calls landed, in order.
    assert len(server_send_calls) == 2
    assert server_send_calls[0][1] == "first turn"
    assert server_send_calls[1][1] == "second turn"
    # The artifact text the executor enqueued comes back on the wire.
    assert "server reply #1" in out1
    assert "first turn" in out1
    assert "server reply #2" in out2
    # Multi-turn routing: both turns hit the SAME server-side foci
    # Session because the executor's `find_or_new(task_slug=
    # context.context_id, …)` matches the existing Session by
    # context_id on turn 2 — even though turn 2's A2A task_id is
    # fresh.
    server_sids = {sid for sid, _ in server_send_calls}
    assert len(server_sids) == 1, (
        f"Expected one server-side session for a multi-turn flow, "
        f"got {server_sids}"
    )


def test_a2a_backend_first_turn_caches_context_id(tmp_path):
    """Single-turn variant of the e2e test, asserting on the
    context_id cache after the call. After one turn the backend
    should have cached the context_id the remote settled on."""
    server_dev = _server_dev(tmp_path)

    with _patch_server_send_stream(server_dev, return_value="hello back"):
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)
        backend = A2ABackend(
            name="a2a:single",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            allow_local=True,  # see e2e test note: per-request SSRF hook
        )
        client_dev = _client_dev(tmp_path)
        client_dev.register_backend(backend)
        sid = client_dev.new_session(
            backend="a2a:single", task_slug="single-shot",
        )
        out = client_dev.send(sid, "hi")

    # Response is wrapped in a provenance envelope so the calling
    # LLM sees a clear trust boundary. Inner text is the server's
    # reply verbatim.
    assert out.startswith("<a2a-peer source=\"http://127.0.0.1:10001\">")
    assert out.endswith("</a2a-peer>")
    assert "hello back" in out
    # Backend cached the remote's context_id — proves the response
    # parsing reached the Task and pulled out context_id (and that
    # the server's executor wrote it correctly into the Task we
    # enqueue).
    assert sid in backend._context_ids
    assert backend._context_ids[sid] == "single-shot"


def test_a2a_backend_caches_agent_card_across_turns(tmp_path):
    """First turn fetches `/.well-known/agent-card.json`; subsequent
    turns reuse the cached card. Verified by counting calls to
    `A2ACardResolver.get_agent_card` on a real ASGI-mounted server."""
    server_dev = _server_dev(tmp_path)
    with _patch_server_send_stream(server_dev, return_value="ok"):
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)
        backend = A2ABackend(
            name="a2a:cache",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            allow_local=True,  # see e2e test note: per-request SSRF hook
        )

        # Patch get_agent_card on the resolver class to count calls.
        from a2a.client import A2ACardResolver
        call_count = {"n": 0}
        real = A2ACardResolver.get_agent_card

        async def counting(self):
            call_count["n"] += 1
            return await real(self)

        with patch.object(A2ACardResolver, "get_agent_card", counting):
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(backend="a2a:cache", task_slug="cache-test")
            client_dev.send(sid, "first")
            client_dev.send(sid, "second")
            client_dev.send(sid, "third")

    # Three turns, ONE card fetch — the cache is doing its job.
    assert call_count["n"] == 1, (
        f"agent card fetched {call_count['n']} times across 3 turns; "
        "expected 1"
    )
    assert backend._agent_card is not None


def test_provenance_wrap_short_circuits_pathological_url(tmp_path):
    """The base_url is interpolated into the envelope's `source=`
    attribute. A URL containing `<` or `>` could otherwise let a
    malicious peer break out of the wrapper. We strip those chars
    in `_wrap_with_provenance`."""
    from src.agents.a2a_backend import _wrap_with_provenance

    out = _wrap_with_provenance(
        "peer text",
        source="http://evil.example/<img src=x onerror=alert(1)>/path",
    )
    # No raw < or > in the source attribute.
    assert "<img" not in out
    assert "onerror" in out  # we don't sanitise the rest, just <>
    # Envelope still well-formed.
    assert out.startswith("<a2a-peer source=\"")
    assert out.endswith("</a2a-peer>")


# ── SSRF defense-in-depth: IP-pin transport + redirect re-check ──────────


class _RecordingTransport(httpx.AsyncBaseTransport):
    """Records every request the wrapper hands it, returns a static
    200 so we can drive a full request lifecycle in-process. Used as
    the inner transport under `_SSRFGuardedTransport` so tests can
    observe what URL the rewriter actually hands off."""

    def __init__(self, body: bytes = b"{}"):
        self.requests: List[httpx.Request] = []
        self._body = body

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, content=self._body, request=request)

    async def aclose(self) -> None:
        return None


def test_ip_pin_rewrites_url_host_to_resolved_ip(monkeypatch):
    """Production path: `_SSRFGuardedTransport` resolves the URL host
    once and rewrites `request.url.host` to the IP literal so httpx's
    connect step uses our pre-validated IP. Pin against a fake
    resolver so the test doesn't depend on real DNS — and so we can
    assert exactly which IP the transport pinned to."""
    public_ip = "93.184.216.34"

    # Patch the underlying resolver in the shared `_ssrf` module —
    # both the per-request hook (via `_ssrf_check_and_resolve_a2a_url`)
    # and the transport's self-validation read through this.
    monkeypatch.setattr(
        "src.runtime._ssrf._resolve_to_ips",
        lambda host: [ipaddress.ip_address(public_ip)],
    )

    inner = _RecordingTransport()
    transport = _SSRFGuardedTransport(inner, allow_local=False, error_factory=A2ABackendError)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get("https://peer.example.com/foo")

    asyncio.run(run())

    assert len(inner.requests) == 1
    seen = inner.requests[0]
    # Pinning happened: the inner transport saw the IP literal, not
    # the original hostname. This is the exact rewrite the DNS-rebind
    # defense relies on — at TCP-connect time, httpx uses the IP, not
    # whatever DNS would return at that moment.
    assert seen.url.host == public_ip
    # SNI override is set so TLS validation uses the original
    # hostname, not the IP literal.
    assert seen.extensions.get("sni_hostname") == "peer.example.com"
    # Host header still carries the original hostname (httpx populates
    # it from the URL at Request build time, before the transport
    # mutates URL.host).
    assert seen.headers["Host"] == "peer.example.com"


def test_dns_rebind_attack_pinned_to_validated_ip(monkeypatch):
    """Simulates the DNS-rebind TOCTOU the spawn-time guard couldn't
    close: an attacker-controlled DNS that returns a public IP for
    the first lookup (passes the guard) and a private IP for any
    later lookup (would bypass if connect re-resolved).

    With IP pinning, the inner transport sees the IP literal we
    resolved at hook time (public). It never connects to the private
    rebind target — even if `socket.getaddrinfo` is called again
    later with adversarial results.
    """
    call_count = [0]

    def rebinder(host, port=None, *args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            ip = "93.184.216.34"  # public — passes the guard
        else:
            ip = "10.0.0.1"  # private — the rebind target
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]

    # Patch in BOTH places `_resolve_to_ips` reads from the socket
    # module — a2a_backend.py and src.runtime._ssrf import socket
    # by reference, but `socket.getaddrinfo` lookup is dynamic.
    monkeypatch.setattr(socket, "getaddrinfo", rebinder)

    inner = _RecordingTransport()
    transport = _SSRFGuardedTransport(inner, allow_local=False, error_factory=A2ABackendError)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get("https://attacker-rebind.example.com/")

    asyncio.run(run())

    # The inner transport saw the public IP — the rebind to 10.0.0.1
    # never made it through. (Even if call_count[0] > 1 by the time
    # the test ends, that means our SSRF check resolved once for
    # validation and `_resolve_to_ips` resolved again for pinning;
    # both happened BEFORE the malicious second response would have
    # mattered, because the SSRF check refuses on a single mixed
    # public/private result and the pin uses the first IP.)
    assert len(inner.requests) == 1
    seen_host = inner.requests[0].url.host
    assert seen_host == "93.184.216.34", (
        f"expected pin to public IP; got {seen_host!r} — DNS rebind "
        f"may have leaked through to the inner transport."
    )
    # And critically: the private rebind IP was never used.
    assert seen_host != "10.0.0.1"


def test_ssrf_transport_refuses_redirect_target_in_private_range(monkeypatch):
    """If httpx (or any SDK that wraps httpx) ever follows a 3xx into
    a private IP, `_SSRFGuardedTransport.handle_async_request` re-runs
    the SSRF check on the new URL and refuses. Pin this directly by
    handing the transport a request with a private-IP URL — same code
    path a redirect-handling layer would hit when it re-dispatches
    the redirect target."""
    inner = _RecordingTransport()
    transport = _SSRFGuardedTransport(inner, allow_local=False, error_factory=A2ABackendError)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            # 169.254.169.254 = AWS IMDS. The classic SSRF target.
            await client.get("http://169.254.169.254/latest/meta-data/")

    with pytest.raises(A2ABackendError) as exc:
        asyncio.run(run())
    assert "SSRF guard" in str(exc.value)
    assert "169.254.169.254" in str(exc.value)
    # The inner transport never saw the request — refused before
    # delegation.
    assert inner.requests == []


def test_async_client_constructed_with_follow_redirects_false(monkeypatch, tmp_path):
    """Pin the explicit `follow_redirects=False` kwarg on the per-turn
    `httpx.AsyncClient`. This is httpx's *current* default but the
    A2A SSRF guard relies on it — flipping the default in a future
    httpx upgrade (or a maintainer who passes a different value here)
    would silently widen the SSRF attack surface to anything reachable
    via 3xx from the validated peer URL.
    """
    captured_kwargs: List[dict] = []
    real_async_client = httpx.AsyncClient

    def capture_init(*args, **kwargs):
        captured_kwargs.append(kwargs)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", capture_init)

    backend = A2ABackend(
        name="a2a:redirect-pin",
        base_url="http://127.0.0.1:9",
        allow_local=True,  # short-circuit the SSRF check; we just
                            # want to inspect AsyncClient kwargs.
    )
    dev = _client_dev(tmp_path)
    dev.register_backend(backend)
    sid = dev.new_session(backend="a2a:redirect-pin", task_slug="redir-pin")
    with pytest.raises(Exception):
        # No server on port 9 → connect error or A2A error; either
        # way `httpx.AsyncClient` was constructed and we can inspect
        # its kwargs.
        dev.send(sid, "ping")

    assert captured_kwargs, "httpx.AsyncClient was never constructed"
    kwargs = captured_kwargs[0]
    assert kwargs.get("follow_redirects") is False, (
        f"AsyncClient must be built with follow_redirects=False; "
        f"got kwargs={kwargs!r}"
    )
    # And the request hook must be wired so any redirect URL the SDK
    # might still try gets re-validated.
    hooks = kwargs.get("event_hooks", {})
    assert "request" in hooks and hooks["request"], (
        f"AsyncClient must have a request event_hook for SSRF re-check; "
        f"got event_hooks={hooks!r}"
    )


def test_request_hook_refuses_private_url_at_send_time(tmp_path):
    """End-to-end through `dev.send`: an A2ABackend whose `base_url`
    points at a private IP (without `allow_local`) is refused by the
    per-request hook before any HTTP work happens.

    This proves the hook is wired even when the transport is the
    default real-network one — it's the per-request belt to the
    spawn-time braces. Without `_SSRFGuardedTransport`'s wrapping or
    a custom test transport, the failure path goes through the hook.
    """
    backend = A2ABackend(
        name="a2a:hook-test",
        base_url="http://10.0.0.1:9",
        # allow_local=False (default) — should refuse the RFC1918 host.
    )
    dev = _client_dev(tmp_path)
    dev.register_backend(backend)
    sid = dev.new_session(
        backend="a2a:hook-test", task_slug="hook-refusal",
    )
    with pytest.raises(A2ABackendError) as exc:
        dev.send(sid, "ping")
    assert "SSRF guard" in str(exc.value)
    assert "10.0.0.1" in str(exc.value)


def test_ip_pin_skipped_for_url_already_an_ip_literal():
    """If the URL host is already an IP literal, there's no DNS to
    rebind on — the spawn-time + per-request SSRF checks have already
    validated the IP, and pinning would be a no-op rewrite. Verify
    we short-circuit cleanly: URL.host unchanged at the inner
    transport, no SNI override added."""
    inner = _RecordingTransport()
    # `allow_local=True` so the per-request SSRF check passes the
    # literal regardless of its public/private status — this test is
    # about the pin-skip path for IP literals, not the range check.
    transport = _SSRFGuardedTransport(inner, allow_local=True, error_factory=A2ABackendError)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get("https://93.184.216.34/foo")

    asyncio.run(run())

    assert len(inner.requests) == 1
    # URL.host unchanged — pinning was a no-op.
    assert inner.requests[0].url.host == "93.184.216.34"
    # No SNI override either — the original IP-literal host is what
    # TLS would have used anyway.
    assert "sni_hostname" not in inner.requests[0].extensions


def test_developer_spawn_forwards_allow_local_to_a2a_backend(monkeypatch):
    """Regression pin for the `allow_local=allow_local` wiring in
    `developer_spawn`. Without it, a caller that opts into local-dev
    via `allow_local=True` would still get refused at request time by
    the new SSRF hook — the spawn-time check would pass but every
    `send()` would fail.
    """
    from src.agents import a2a_backend as a2a_module
    from src.runtime import developer_mcp_server

    constructed_with: List[dict] = []

    class StubA2A:
        def __init__(self, name, base_url, auth_header=None,
                     httpx_transport=None, allow_local=False, **_kw):
            self.name = name
            self.base_url = base_url
            self.allow_local = allow_local
            constructed_with.append({
                "base_url": base_url,
                "allow_local": allow_local,
            })

        def send(self, session, prompt, run_argv):
            return "stub"

    monkeypatch.setattr(a2a_module, "A2ABackend", StubA2A)
    # Reset the singleton so the spawn picks up our stubbed backend.
    monkeypatch.setattr(developer_mcp_server, "_sub_developer", None)

    res = developer_mcp_server.developer_spawn(
        backend="a2a",
        a2a_url="http://127.0.0.1:9999/",
        allow_local=True,
    )
    assert res["ok"] is True
    assert constructed_with == [{
        "base_url": "http://127.0.0.1:9999/",
        "allow_local": True,
    }]


# ── /review-driven follow-ups (round-2 on PR #463) ───────────────────────


def test_userinfo_redacted_from_ssrf_error_messages():
    """Credentials embedded in `a2a_url` userinfo (`user:pass@host/`)
    must NOT appear verbatim in the SSRF error messages — those
    messages get raised as `A2ABackendError`, propagate to logs, agent
    transcripts, and potentially peer-visible responses. Pin the
    redaction so a future refactor can't reintroduce the leak.
    """
    from src.runtime._ssrf import _ssrf_check_a2a_url

    # Private host so the IP-range gate fires AND the resolved-IP error
    # path includes the redacted URL.
    err = _ssrf_check_a2a_url(
        "http://admin:secret-token@10.0.0.1/api", allow_local=False,
    )
    assert err is not None
    assert "secret-token" not in err, (
        f"userinfo password leaked into error message: {err!r}"
    )
    assert "admin" not in err, (
        f"userinfo username leaked into error message: {err!r}"
    )
    # Redacted form is recognisable.
    assert "***@" in err, (
        f"expected '***@' redaction marker in error; got: {err!r}"
    )

    # Non-http scheme path — same redaction applies.
    err2 = _ssrf_check_a2a_url(
        "file://admin:secret-token@example.com/foo", allow_local=False,
    )
    assert err2 is not None
    assert "secret-token" not in err2
    assert "***@" in err2


def test_userinfo_passthrough_when_no_credentials():
    """The redactor must be a no-op for URLs without userinfo — we
    don't want a `***@` marker spuriously appearing in messages for
    plain URLs."""
    from src.runtime._ssrf import _redact_userinfo

    plain = "https://peer.example.com:8443/foo"
    assert _redact_userinfo(plain) == plain


def test_ip_pin_sets_explicit_host_header_to_original_hostname(monkeypatch):
    """Defensive contract pin: the transport must set `Host:` to the
    original hostname AFTER rewriting URL.host to the IP. Today httpx
    populates `Host` from the URL at Request build time so the rewrite
    leaves the header alone, but that's an implementation detail. A
    future httpx that regenerates `Host` from URL.host at send time
    (now the IP literal) would silently break vhosting on the peer
    side. Setting the header explicitly makes the contract code-
    enforced rather than upstream-inherited.
    """
    public_ip = "93.184.216.34"
    monkeypatch.setattr(
        "src.runtime._ssrf._resolve_to_ips",
        lambda host: [ipaddress.ip_address(public_ip)],
    )

    inner = _RecordingTransport()
    transport = _SSRFGuardedTransport(inner, allow_local=False, error_factory=A2ABackendError)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get("https://peer.example.com:8443/foo")

    asyncio.run(run())

    seen = inner.requests[0]
    # URL.host got rewritten to the IP literal (existing pin behavior).
    assert seen.url.host == public_ip
    # AND the Host: header explicitly carries hostname:port.
    host_header = seen.headers.get("Host", "")
    assert host_header == "peer.example.com:8443", (
        f"Host header must carry original hostname:port; got: "
        f"{host_header!r}"
    )


def test_ip_pin_handles_ipv6_resolved_address(monkeypatch):
    """IPv6 path: when `_resolve_to_ips` returns an IPv6 address,
    `request.url.copy_with(host=...)` must produce a valid URL and
    the inner transport must see a parseable IPv6 host. The original
    hostname stays as the SNI override."""
    monkeypatch.setattr(
        "src.runtime._ssrf._resolve_to_ips",
        lambda host: [ipaddress.ip_address("2001:db8::1")],
    )

    inner = _RecordingTransport()
    transport = _SSRFGuardedTransport(inner, allow_local=True, error_factory=A2ABackendError)
    # allow_local=True keeps the IPv6 doc-range from being refused
    # (2001:db8::/32 is documentation-only and falls in the reserved
    # set per ipaddress.is_reserved on some Pythons; allow_local
    # short-circuits the range gate for this test).

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            await client.get("https://peer-v6.example.com/path")

    asyncio.run(run())

    seen = inner.requests[0]
    # httpx URL.host returns the IPv6 string without brackets, but
    # str(URL) wraps with brackets. Either way the rewrite landed.
    assert seen.url.host == "2001:db8::1"
    assert "[2001:db8::1]" in str(seen.url)
    # SNI still pointed at the original hostname for cert validation.
    assert seen.extensions.get("sni_hostname") == "peer-v6.example.com"
    # Host header carries the original hostname.
    assert seen.headers.get("Host") == "peer-v6.example.com"


def test_hook_to_transport_handoff_uses_single_dns_resolve(monkeypatch):
    """The production path is hook-resolves-and-stashes →
    transport-pops-and-rewrites. The transport's self-validate
    fallback should NOT fire when the hook is wired (otherwise we'd
    do TWO DNS resolutions per request, re-opening the rebind window
    we closed). Pin this by counting `_resolve_to_ips` invocations
    when both the hook and the wrapping transport are in play.

    Round-trips dev.send → A2ABackend._send_async, which is the
    production wiring (event_hooks={'request':[hook]} +
    transport=_SSRFGuardedTransport(...)).
    """
    public_ip = "93.184.216.34"
    resolve_calls: List[str] = []

    def counting_resolve(host: str):
        resolve_calls.append(host)
        return [ipaddress.ip_address(public_ip)]

    # Patch in the _ssrf module — both the hook and the transport's
    # self-validate read the same module-level helper.
    monkeypatch.setattr(
        "src.runtime._ssrf._resolve_to_ips", counting_resolve,
    )

    # Stub the inner network transport so we never actually connect.
    captured: List[httpx.Request] = []

    real_async_http_transport = httpx.AsyncHTTPTransport

    class _StubInnerTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request):
            captured.append(request)
            # A2A SDK expects JSON; return an empty-but-valid agent
            # card error so we abort cleanly mid-protocol after the
            # one HTTP request landed.
            return httpx.Response(
                500, content=b"{}", request=request,
            )

        async def aclose(self):
            return None

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", _StubInnerTransport)
    try:
        backend = A2ABackend(
            name="a2a:handoff",
            base_url="https://handoff.example.com/",
        )

        async def run():
            await backend._send_async(
                _make_session("handoff-test"), "ping",
            )

        # The agent-card fetch will fail with the 500 we return, but
        # we only care about the resolve count up to that point — one
        # HTTP request → one DNS resolve.
        with pytest.raises(Exception):
            asyncio.run(run())
    finally:
        monkeypatch.setattr(httpx, "AsyncHTTPTransport", real_async_http_transport)

    # Critical assertion: ONE resolve per HTTP request, not two.
    # Pre-fix (or with a regression that drops the hook stash), the
    # transport's self-validate would fire AND resolve again, doubling
    # the count.
    assert len(captured) >= 1, "expected at least one HTTP request"
    requests_made = len(captured)
    assert len(resolve_calls) == requests_made, (
        f"expected exactly one DNS resolve per HTTP request; "
        f"got {len(resolve_calls)} resolves for {requests_made} requests "
        f"(hosts: {resolve_calls!r})"
    )


def _make_session(task_slug: str):
    """Minimal Session shim for `_send_async` — only `id` and
    `task_slug` are read by the backend before the agent-card fetch
    happens."""
    from src.agents.developer import Session
    return Session(id="t-" + task_slug, backend="a2a:test", task_slug=task_slug)


def test_async_client_kwargs_pin_does_not_swallow_unrelated_errors(
    monkeypatch, tmp_path,
):
    """Tighten the existing `pytest.raises(Exception)` test: assert
    the failure path raises a *known* exception type (A2ABackendError
    from the SSRF hook OR the connect-error chain when the hook is
    bypassed). Catches a regression where the AsyncClient construction
    breaks and the test still passes via a swallowed AttributeError.
    """
    captured_kwargs: List[dict] = []
    real_async_client = httpx.AsyncClient

    def capture_init(*args, **kwargs):
        captured_kwargs.append(kwargs)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", capture_init)

    backend = A2ABackend(
        name="a2a:redirect-pin-strict",
        base_url="http://127.0.0.1:9",
        allow_local=True,  # SSRF check passes; failure must come
                            # from the connect path, not the guard.
    )
    dev = _client_dev(tmp_path)
    dev.register_backend(backend)
    sid = dev.new_session(
        backend="a2a:redirect-pin-strict", task_slug="redir-pin-strict",
    )

    # The connect to port 9 fails with a known A2A/HTTP error chain
    # (the SDK wraps connect errors in its own AgentCardResolutionError).
    # Accept that surface; reject TypeError/AttributeError/etc., which
    # would mean the AsyncClient construction broke and the test was
    # papering over it.
    from a2a.client.errors import AgentCardResolutionError
    with pytest.raises(
        (A2ABackendError, httpx.HTTPError, OSError, AgentCardResolutionError),
    ):
        dev.send(sid, "ping")

    assert captured_kwargs, "httpx.AsyncClient was never constructed"
    kwargs = captured_kwargs[0]
    assert kwargs.get("follow_redirects") is False
    assert "request" in kwargs.get("event_hooks", {})


# ── Phase 4: A2ABackend.send_stream forwards chunks live ────────────────────


def test_a2a_backend_send_stream_yields_chunks_live_end_to_end(tmp_path):
    """End-to-end check that each artifact_update event from the
    server-side executor surfaces as a distinct chunk on the
    `A2ABackend.send_stream` consumer side. Three chunks emitted by
    the server → three chunks observed inside the provenance envelope
    on the client. This is the load-bearing Phase 4 test for the
    backend half (the server-side wire shape is pinned in
    test_developer_a2a_server.py).
    """
    server_dev = _server_dev(tmp_path)

    # Server-side stream that yields three distinct chunks. Mirrors
    # what a Phase 2 ClaudeFamilyBackend.send_stream would produce:
    # incremental stdout lines as the CLI runs.
    async def fake_server_stream(sid, prompt):
        for chunk in ["alpha\n", "beta\n", "gamma"]:
            yield Chunk(text=chunk)

    with patch.object(server_dev, "send_stream", side_effect=fake_server_stream):
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)
        backend = A2ABackend(
            name="a2a:stream",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            allow_local=True,
        )
        client_dev = _client_dev(tmp_path)
        client_dev.register_backend(backend)
        sid = client_dev.new_session(
            backend="a2a:stream", task_slug="stream-shot",
        )

        # Drive client-side `send_stream` and collect every yielded chunk.
        async def collect():
            return [
                c async for c in client_dev.send_stream(sid, "p")
            ]
        chunks = asyncio.run(collect())

    # Wire shape on the client side:
    # 1. Opening provenance tag (one chunk on its own)
    # 2. Each server-side artifact_update text (joined with leading "\n"
    #    on chunks 2..N to match sync `"\n".join(...)`)
    # 3. Closing provenance tag with leading "\n"
    texts = [c.text for c in chunks]
    assert texts[0].startswith('<a2a-peer source="http://127.0.0.1:10001">'), (
        f"first chunk should be the opening provenance tag; got {texts[0]!r}"
    )
    assert texts[-1] == "\n</a2a-peer>", (
        f"last chunk should be the closing provenance tag; got {texts[-1]!r}"
    )
    inner = texts[1:-1]
    # Three server-side chunks → three inner chunks. The first inner
    # chunk is verbatim; subsequent chunks have a leading "\n"
    # separator (matches `_send_async`'s `"\n".join(...)`).
    assert len(inner) == 3, (
        f"expected 3 streamed inner chunks, got {len(inner)}: {inner}"
    )
    assert inner[0] == "alpha\n"
    assert inner[1] == "\nbeta\n"
    assert inner[2] == "\ngamma"

    # Sanity: the joined output equals what sync `send` would have
    # produced (preserving PR #457's "\n".join behaviour). This is the
    # invariant any consumer of `send_stream` can rely on.
    streamed = "".join(texts)
    assert streamed == (
        '<a2a-peer source="http://127.0.0.1:10001">\n'
        "alpha\n\nbeta\n\ngamma\n</a2a-peer>"
    )


def test_a2a_backend_send_stream_concat_matches_sync_send(tmp_path):
    """`"".join(c.text async for c in send_stream(...))` ≡ `send(...)`.
    This is the invariant the protocol design promises (design doc
    §3.4): consumers that don't care about live streaming can still
    treat `send_stream` as a sync `send` equivalent by concatenating.

    Pinned via the same fake server emitting the same chunks for both
    paths; sync produces the wrap-with-provenance output, streaming
    produces chunks that concatenate to the same string.
    """
    server_dev = _server_dev(tmp_path)

    async def fake_server_stream(sid, prompt):
        for chunk in ["one", "two", "three"]:
            yield Chunk(text=chunk)

    with patch.object(server_dev, "send_stream", side_effect=fake_server_stream):
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)
        backend = A2ABackend(
            name="a2a:parity",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            allow_local=True,
        )
        client_dev = _client_dev(tmp_path)
        client_dev.register_backend(backend)

        # Sync path
        sid_sync = client_dev.new_session(
            backend="a2a:parity", task_slug="sync-parity",
        )
        sync_out = client_dev.send(sid_sync, "p")

        # Streaming path
        sid_stream = client_dev.new_session(
            backend="a2a:parity", task_slug="stream-parity",
        )

        async def collect():
            return "".join([
                c.text async for c in client_dev.send_stream(sid_stream, "p")
            ])
        stream_out = asyncio.run(collect())

    assert sync_out == stream_out, (
        f"send / send_stream divergence: sync produced {sync_out!r}, "
        f"streaming produced {stream_out!r}"
    )


# ── client-side push receiver ──────────────────────────────────────────────

# Tests for `PushReceiver` (HMAC verification, replay-window guard,
# routing by receiver_id) plus the `A2ABackend.push_receiver` wiring
# that drives a peer's webhook delivery and unblocks on the terminal
# notification — without holding the SendMessage HTTP connection
# open for the duration of the turn.


def _push_envelope(secret: str, body_dict: dict) -> tuple[dict, bytes]:
    """Build (headers, body) for a signed push delivery to the receiver.
    Mirrors the production `_a2a_push.SignedPushNotificationSender`
    serialisation byte-for-byte (sort_keys + comma separator) so the
    HMAC signs exactly what the receiver hashes.
    """
    import json as _json
    import time as _time

    from src.runtime._a2a_push import compute_signature

    body = _json.dumps(
        body_dict, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")
    ts = str(int(_time.time()))
    sig = compute_signature(secret, ts, body)
    return {
        "X-A2A-Notification-Timestamp": ts,
        "X-A2A-Notification-Signature": sig,
        "Content-Type": "application/json",
    }, body


@pytest.mark.asyncio
async def test_receiver_validates_hmac_and_rejects_unsigned():
    """A POST without the signature headers gets a 401 — receivers
    must never accept unsigned deliveries by default. Otherwise any
    host that knows the receiver URL could poison the conversation."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")
    receptor = receiver.allocate(secret="shh")

    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        # No signature headers → 401.
        resp = await client.post(
            f"/_a2a/push/{receptor.receiver_id}", content=b"{}",
        )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_receiver_rejects_replayed_notification():
    """A timestamp outside the replay window is rejected even with a
    valid signature. Stale POSTs (e.g. a captured delivery replayed
    days later) must not be accepted — the timestamp is bound into
    the MAC precisely so this gate works."""
    import json as _json
    import time as _time

    from src.runtime._a2a_push import compute_signature
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")
    receptor = receiver.allocate(secret="shh")

    # Sign a payload with a stale timestamp (1 hour ago).
    body = _json.dumps({"task": {"id": "x"}}, separators=(",", ":"),
                        sort_keys=True).encode("utf-8")
    stale_ts = str(int(_time.time()) - 3600)
    sig = compute_signature("shh", stale_ts, body)

    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        resp = await client.post(
            f"/_a2a/push/{receptor.receiver_id}",
            content=body,
            headers={
                "X-A2A-Notification-Timestamp": stale_ts,
                "X-A2A-Notification-Signature": sig,
                "Content-Type": "application/json",
            },
        )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_receiver_rejects_oversized_timestamp():
    """A peer sending an absurdly-long timestamp header must be
    rejected before `int()` parses it. Python's int parser is O(n^2)
    on input length, so a megabyte-long ASCII digit run would burn
    real CPU before the cheap replay-window check ever ran. The
    receiver caps the header width at 12 chars (covers unix epoch
    through year 33658) — anything wider is malformed by definition."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")
    receptor = receiver.allocate(secret="shh")

    # 100-char digit run. Long enough to trip the width guard, short
    # enough that the test itself runs fast even if the guard ever
    # regressed.
    oversized_ts = "1" * 100
    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        resp = await client.post(
            f"/_a2a/push/{receptor.receiver_id}",
            content=b"{}",
            headers={
                "X-A2A-Notification-Timestamp": oversized_ts,
                # Signature value doesn't matter — the timestamp gate
                # short-circuits before we ever recompute.
                "X-A2A-Notification-Signature": "sha256=" + "0" * 64,
                "Content-Type": "application/json",
            },
        )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_receiver_unknown_id_returns_404():
    """A POST to a receiver_id we never allocated (or one we already
    deallocated) is a 404, not a 401. The id is part of the URL —
    leaking timing info on whether an id "would" be valid is OK; the
    HMAC is the actual gate."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")

    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        resp = await client.post(
            "/_a2a/push/never-allocated",
            content=b"{}",
            headers={
                "X-A2A-Notification-Timestamp": "1700000000",
                "X-A2A-Notification-Signature": "sha256=" + "0" * 64,
            },
        )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_receiver_aggregates_artifacts_and_fires_terminal():
    """Happy path: a sequence of artifact_update events followed by a
    terminal Task event fires the terminal_event and the aggregated
    artifact text matches what the streaming path would have collected."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")
    receptor = receiver.allocate(secret="shh")

    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        # Two artifact_update chunks.
        for chunk in ("hello ", "world"):
            headers, body = _push_envelope("shh", {
                "artifact_update": {
                    "artifact": {"parts": [{"text": chunk}]},
                },
            })
            r = await client.post(
                f"/_a2a/push/{receptor.receiver_id}",
                content=body, headers=headers,
            )
            assert r.status_code == 202

        # Terminal Task event.
        headers, body = _push_envelope("shh", {
            "task": {
                "id": "task-abc",
                "status": {"state": "TASK_STATE_COMPLETED"},
            },
        })
        r = await client.post(
            f"/_a2a/push/{receptor.receiver_id}",
            content=body, headers=headers,
        )
        assert r.status_code == 202

    # Terminal event fires; aggregated text matches.
    text = await asyncio.wait_for(
        receptor.wait_for_terminal(timeout=1.0), timeout=2.0,
    )
    assert text == "hello \nworld"
    assert receptor.observed_task_id == "task-abc"


# ── A2ABackend push integration ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_send_falls_back_to_synchronous_when_peer_lacks_capability(tmp_path):
    """When the peer's agent card has `push_notifications=False`, the
    backend uses the existing streaming path even if a `push_receiver`
    is wired. The receiver stays unused; the response is identical to
    the no-receiver case."""
    from src.runtime._a2a_push_receiver import PushReceiver

    server_dev = _server_dev(tmp_path)
    with _patch_server_send_stream(server_dev, return_value="hi-sync"):
        # Default build_app: push_notifications=False.
        app = build_app(server_dev, host="127.0.0.1", port=10001)
        transport = httpx.ASGITransport(app=app)

        receiver = PushReceiver(base_url="http://test-recv")
        backend = A2ABackend(
            name="a2a:nopush",
            base_url="http://127.0.0.1:10001",
            httpx_transport=transport,
            allow_local=True,
            push_receiver=receiver,
        )
        client_dev = _client_dev(tmp_path)
        client_dev.register_backend(backend)
        sid = client_dev.new_session(
            backend="a2a:nopush", task_slug="nopush-test",
        )
        # `client_dev.send` is sync and uses asyncio.run() internally;
        # `to_thread` keeps it off the running event loop this test
        # is dispatched on.
        out = await asyncio.to_thread(client_dev.send, sid, "p")
    # Streaming path + provenance wrap. Receiver allocated zero
    # receptors — push code never ran.
    assert "hi-sync" in out
    assert receiver._receptors == {}


@pytest.mark.asyncio
async def test_send_force_synchronous_overrides_capability(tmp_path):
    """Even with peer capability AND a receiver, `force_synchronous=True`
    routes through the streaming path. Operator escape hatch for
    cases where push has surfaced a regression in production."""
    from src.runtime._a2a_push_receiver import PushReceiver

    server_dev = _server_dev(tmp_path)
    receiver = PushReceiver(base_url="http://test-recv")
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=receiver.app),
        base_url="http://test-recv",
    )
    try:
        with _patch_server_send_stream(server_dev, return_value="hi-forced"):
            app = build_app(
                server_dev,
                host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )
            transport = httpx.ASGITransport(app=app)

            backend = A2ABackend(
                name="a2a:forced",
                base_url="http://127.0.0.1:10001",
                httpx_transport=transport,
                allow_local=True,
                push_receiver=receiver,
                force_synchronous=True,
            )
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(
                backend="a2a:forced", task_slug="forced-test",
            )
            out = await asyncio.to_thread(client_dev.send, sid, "p")
    finally:
        await push_client.aclose()
    assert "hi-forced" in out
    # No receptors allocated under force_synchronous.
    assert receiver._receptors == {}


@pytest.mark.asyncio
async def test_send_via_push_round_trips_response(tmp_path):
    """End-to-end: the peer advertises push, the backend has a
    receiver, the backend dispatches with `return_immediately=True`,
    the peer's executor fires push deliveries against our receiver,
    the backend unblocks and returns the aggregated text wrapped in
    provenance — matching what the streaming path would have produced."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-client-recv")

    # The server's push httpx client routes POSTs to `<receiver-base>/...`
    # into the receiver's Starlette app via ASGITransport. Hostname
    # doesn't matter — ASGITransport ignores it and routes everything
    # to the mounted app.
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=receiver.app),
        base_url="http://test-client-recv",
    )

    server_dev = _server_dev(tmp_path)
    with _patch_server_send_stream(server_dev, return_value="hello via push"):
        try:
            app = build_app(
                server_dev,
                host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )
            transport = httpx.ASGITransport(app=app)

            backend = A2ABackend(
                name="a2a:push",
                base_url="http://127.0.0.1:10001",
                httpx_transport=transport,
                allow_local=True,
                push_receiver=receiver,
                push_terminal_timeout_seconds=10.0,
            )
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(
                backend="a2a:push", task_slug="push-roundtrip",
            )
            out = await asyncio.to_thread(client_dev.send, sid, "p")
        finally:
            await push_client.aclose()

    assert "hello via push" in out
    # Provenance envelope marks it as untrusted peer output.
    assert "<a2a-peer source=" in out
    # Receptor was allocated AND deallocated by the cleanup branch.
    assert receiver._receptors == {}


@pytest.mark.asyncio
async def test_send_via_push_registers_webhook_with_peer(tmp_path):
    """Capture the `taskPushNotificationConfig` the backend sends in
    the SendMessage params — assert URL points at our receiver and
    a non-empty token was generated. We snoop the configs that
    actually got persisted in the SDK's in-memory store; that's what
    drives the SignedPushNotificationSender's lookup."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-client-recv")
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=receiver.app),
        base_url="http://test-client-recv",
    )

    server_dev = _server_dev(tmp_path)
    captured_configs: List[dict] = []

    # Patch the SDK's in-memory store so we observe what the backend
    # registered. The store is exposed on the request handler —
    # `_extract_request_handler` from the push test file.
    try:
        with _patch_server_send_stream(server_dev, return_value="hi"):
            app = build_app(
                server_dev,
                host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )

            # Reach into the push config store and wrap its set() to
            # capture every registration.
            from tests.test_developer_a2a_push import (
                _extract_request_handler,
            )
            handler = _extract_request_handler(app)
            store = handler._push_config_store
            real_set = store.set_info

            async def capturing_set(*args, **kwargs):
                # SDK signature: set_info(self, task_id,
                # notification_config, context). `notification_config`
                # IS the TaskPushNotificationConfig — its fields (url,
                # token, id) are at the top level, not nested under
                # `push_notification_config`.
                if len(args) >= 2:
                    task_id_arg, info_arg = args[0], args[1]
                else:
                    task_id_arg = kwargs.get("task_id")
                    info_arg = (
                        kwargs.get("notification_config")
                        or kwargs.get("info")
                    )
                captured_configs.append({
                    "task_id": task_id_arg,
                    "url": info_arg.url,
                    "token": info_arg.token,
                    "id": info_arg.id,
                })
                return await real_set(*args, **kwargs)

            store.set_info = capturing_set

            transport = httpx.ASGITransport(app=app)
            backend = A2ABackend(
                name="a2a:push-cap",
                base_url="http://127.0.0.1:10001",
                httpx_transport=transport,
                allow_local=True,
                push_receiver=receiver,
                push_terminal_timeout_seconds=10.0,
            )
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(
                backend="a2a:push-cap", task_slug="push-register",
            )
            await asyncio.to_thread(client_dev.send, sid, "p")
    finally:
        await push_client.aclose()

    assert captured_configs, (
        "no push configs captured — backend did not register a webhook"
    )
    cfg = captured_configs[0]
    # URL points at our receiver, with an `_a2a/push/<id>` suffix.
    assert cfg["url"].startswith("http://test-client-recv")
    assert "/_a2a/push/" in cfg["url"]
    # Token is the per-receptor secret — non-empty, URL-safe.
    assert cfg["token"] and len(cfg["token"]) >= 32
    # Config id matches the URL-tail receiver_id (1:1 mapping by
    # design — saves us tracking two separate ids).
    assert cfg["url"].endswith(cfg["id"])


@pytest.mark.asyncio
async def test_send_via_push_cleans_up_config_on_completion(tmp_path):
    """After the terminal delivery, the backend issues
    `DeleteTaskPushNotificationConfig` so the peer doesn't keep the
    registration on file. Capture the JSON-RPC method on the wire
    by intercepting the http client's POSTs."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-client-recv")
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=receiver.app),
        base_url="http://test-client-recv",
    )

    server_dev = _server_dev(tmp_path)
    methods_seen: List[str] = []
    try:
        with _patch_server_send_stream(server_dev, return_value="hi"):
            app = build_app(
                server_dev,
                host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )

            class _CaptureTransport(httpx.ASGITransport):
                async def handle_async_request(self, request):
                    if request.method == "POST":
                        try:
                            body = await request.aread()
                            if body:
                                import json as _json
                                doc = _json.loads(body)
                                if isinstance(doc, dict) and "method" in doc:
                                    methods_seen.append(doc["method"])
                        except Exception:
                            pass
                    return await super().handle_async_request(request)

            transport = _CaptureTransport(app=app)
            backend = A2ABackend(
                name="a2a:push-cleanup",
                base_url="http://127.0.0.1:10001",
                httpx_transport=transport,
                allow_local=True,
                push_receiver=receiver,
                push_terminal_timeout_seconds=10.0,
            )
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(
                backend="a2a:push-cleanup", task_slug="push-cleanup",
            )
            await asyncio.to_thread(client_dev.send, sid, "p")
    finally:
        await push_client.aclose()

    assert "DeleteTaskPushNotificationConfig" in methods_seen, (
        f"no Delete call after terminal delivery; saw methods: "
        f"{methods_seen}"
    )


# ── push receiver: review-feedback fixes ────────────────────────────────────


@pytest.mark.asyncio
async def test_receiver_drops_late_deliveries_after_terminal():
    """A delivery arriving AFTER the terminal event is set must be
    dropped, NOT appended to `_artifacts`. Otherwise a slow peer that
    keeps POSTing past terminal could mutate the join string between
    `event.wait()` returning and `\\n.join` running on the awaiter
    (race) AND grow `_artifacts` unboundedly (memory leak)."""
    from src.runtime._a2a_push_receiver import PushReceiver

    receiver = PushReceiver(base_url="http://test-recv")
    receptor = receiver.allocate(secret="shh")

    transport = httpx.ASGITransport(app=receiver.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test-recv",
    ) as client:
        # Terminal first.
        headers, body = _push_envelope("shh", {
            "task": {
                "id": "task-X",
                "status": {"state": "TASK_STATE_COMPLETED"},
            },
        })
        r = await client.post(
            f"/_a2a/push/{receptor.receiver_id}",
            content=body, headers=headers,
        )
        assert r.status_code == 202

        # Late artifact_update — must NOT be aggregated.
        headers, body = _push_envelope("shh", {
            "artifactUpdate": {
                "artifact": {"parts": [{"text": "LATE"}]},
            },
        })
        r = await client.post(
            f"/_a2a/push/{receptor.receiver_id}",
            content=body, headers=headers,
        )
        # The receiver still ACKs (so the peer's retry logic doesn't
        # spin), but the receptor doesn't consume the chunk.
        assert r.status_code == 202

    text = await asyncio.wait_for(
        receptor.wait_for_terminal(timeout=1.0), timeout=2.0,
    )
    assert "LATE" not in text


@pytest.mark.asyncio
async def test_receiver_caps_concurrent_receptors():
    """`max_receptors` bounds the in-flight registry. Allocating
    one past the cap raises `PushReceiverFull` so a leaking caller
    surfaces as a clean error rather than unbounded memory growth."""
    from src.runtime._a2a_push_receiver import PushReceiver, PushReceiverFull

    receiver = PushReceiver(base_url="http://test-recv", max_receptors=2)
    a = receiver.allocate(secret="s1")
    b = receiver.allocate(secret="s2")
    with pytest.raises(PushReceiverFull):
        receiver.allocate(secret="s3")
    # Deallocating frees a slot; new allocate succeeds.
    receiver.deallocate(a.receiver_id)
    c = receiver.allocate(secret="s4")
    assert c.receiver_id != a.receiver_id


@pytest.mark.asyncio
async def test_send_via_push_raises_on_terminal_timeout(tmp_path):
    """If the peer never delivers a terminal push, the backend's
    `wait_for_terminal` times out and `_send_via_push` raises
    `A2ABackendError` rather than blocking forever or silently
    returning empty text. Operators can flip `force_synchronous=True`
    to recover."""
    from src.runtime._a2a_push_receiver import PushReceiver

    # Receiver that never receives any deliveries: we mount the
    # receiver app on the peer's push httpx client, but the peer's
    # executor never gets to fire (we make `send_stream` block
    # forever). Force a short timeout so the test runs in <2s.
    receiver = PushReceiver(base_url="http://test-recv")
    push_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=receiver.app),
        base_url="http://test-recv",
    )

    server_dev = _server_dev(tmp_path)

    async def hang_stream(sid, prompt):
        # Block forever — no events emitted, no push deliveries.
        await asyncio.Event().wait()
        yield  # unreachable; makes this an async generator

    try:
        with patch.object(
            server_dev, "send_stream", side_effect=hang_stream,
        ):
            app = build_app(
                server_dev,
                host="127.0.0.1", port=10001,
                enable_push_notifications=True,
                push_httpx_client=push_client,
                push_allow_local=True,
            )
            transport = httpx.ASGITransport(app=app)
            backend = A2ABackend(
                name="a2a:push-timeout",
                base_url="http://127.0.0.1:10001",
                httpx_transport=transport,
                allow_local=True,
                push_receiver=receiver,
                push_terminal_timeout_seconds=1.0,
            )
            client_dev = _client_dev(tmp_path)
            client_dev.register_backend(backend)
            sid = client_dev.new_session(
                backend="a2a:push-timeout", task_slug="push-timeout",
            )
            with pytest.raises(A2ABackendError) as exc_info:
                await asyncio.to_thread(client_dev.send, sid, "p")
    finally:
        await push_client.aclose()
    # Error message names the configured timeout so an operator
    # tracing a failed turn knows which dial to twist.
    assert "1.0s" in str(exc_info.value) or "1s" in str(exc_info.value).lower()
    # Receptor was deallocated even on timeout.
    assert receiver._receptors == {}
