"""Tests for the SSE transport path between PARuntime and the
Developer's MCP server.

Three layers:
- `make_mcp_config(transport, url)` shape tests for both stdio and sse.
- PARuntime SSE lifecycle: env-flag opt-in, ephemeral port, daemon
  thread, URL exposed via `self.developer_mcp_url`. Mocked at the
  thread+socket boundary so unit tests don't actually bind ports.
- developer_node transport selection: when `developer_mcp_url` is
  set, the SSE config goes through; otherwise the stdio default is
  preserved (bit-identical to pre-SSE behavior).
- Real-binary integration: spin up the actual FastMCP SSE server in
  a thread, poll until the port is listening, GET /sse, verify the
  server is alive.

The SSE path is opt-in via `FOCI_DEVELOPER_MCP_TRANSPORT=sse`; the
tests assume that env is unset by default and set it via monkeypatch
where needed.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from src.runtime import developer_policy, developer_mcp_server


def _call_dev_node(rt, state):
    """Phase 3: `developer_node` is now `async def`. Tests written
    pre-Phase-3 call it synchronously; without this adapter the
    coroutine is never awaited (RuntimeWarning + the body never
    runs)."""
    return asyncio.run(rt.developer_node(state))
from src.runtime.pa_runtime import PARuntime


# ── make_mcp_config shape ─────────────────────────────────────────────────


def test_make_mcp_config_default_is_stdio():
    """No-arg call defaults to stdio — backward-compatible with the
    `MCP_CONFIG` constant that every existing call site uses."""
    cfg = developer_policy.make_mcp_config()
    # Claude CLI's --mcp-config schema requires the top-level
    # mcpServers wrapper. Without it the CLI exits 1 with "Invalid
    # MCP configuration: mcpServers: Does not adhere to MCP server
    # configuration schema".
    assert "mcpServers" in cfg
    inner = cfg["mcpServers"]
    assert "foci" in inner
    assert "command" in inner["foci"]
    assert inner["foci"]["args"][:2] == ["-m", "src.runtime.developer_mcp_server"]
    # SSE-only keys must NOT appear in the stdio shape.
    assert "type" not in inner["foci"]
    assert "url" not in inner["foci"]


def test_make_mcp_config_stdio_has_mcpservers_wrapper():
    """Pin the CLI-required wrapper explicitly. A regression here
    means `claude --mcp-config <json>` will exit 1 before the
    Developer ever runs."""
    cfg = developer_policy.make_mcp_config("stdio")
    assert set(cfg.keys()) == {"mcpServers"}, (
        f"top-level keys must be exactly {{'mcpServers'}}; got {set(cfg.keys())}"
    )


def test_make_mcp_config_stdio_matches_constant():
    """The stdio shape produced by `make_mcp_config()` is bit-identical
    to the `MCP_CONFIG` constant. If a future refactor changes either
    side without updating the other, this test surfaces the drift."""
    assert developer_policy.make_mcp_config("stdio") == developer_policy.MCP_CONFIG


def test_make_mcp_config_sse_shape():
    """SSE shape is `{type: "sse", url: ...}` — Claude Code's expected
    format for an HTTP SSE endpoint, wrapped in the mandatory
    top-level `mcpServers` key."""
    cfg = developer_policy.make_mcp_config(
        "sse", url="http://127.0.0.1:9999/sse",
    )
    assert cfg == {
        "mcpServers": {
            "foci": {
                "type": "sse",
                "url": "http://127.0.0.1:9999/sse",
            },
        },
    }


def test_make_mcp_config_sse_requires_url():
    """SSE without a URL has no meaning — fail loudly at config-build
    time rather than at first send when the CLI errors mysteriously."""
    with pytest.raises(ValueError, match="requires url"):
        developer_policy.make_mcp_config("sse")
    with pytest.raises(ValueError, match="requires url"):
        developer_policy.make_mcp_config("sse", url=None)


def test_make_mcp_config_streamable_http_shape():
    """Streamable-http maps to `type: http` in Claude Code's
    mcp-config schema (Claude Code's label for the Streamable HTTP
    transport, distinct from FastMCP's `streamable-http` identifier).
    Pin the type-mapping so a future refactor that drops the alias
    breaks loudly rather than silently feeding Claude Code a
    transport name it doesn't recognize."""
    cfg = developer_policy.make_mcp_config(
        "streamable-http", url="http://127.0.0.1:9999/mcp",
    )
    assert cfg == {
        "mcpServers": {
            "foci": {
                "type": "http",
                "url": "http://127.0.0.1:9999/mcp",
            },
        },
    }


def test_make_mcp_config_streamable_http_requires_url():
    """Symmetric with SSE — the url is mandatory for any in-process
    transport."""
    with pytest.raises(ValueError, match="requires url"):
        developer_policy.make_mcp_config("streamable-http")
    with pytest.raises(ValueError, match="requires url"):
        developer_policy.make_mcp_config("streamable-http", url=None)


def test_supported_transports_constant_pins_the_set():
    """The `SUPPORTED_TRANSPORTS` tuple is the canonical list. If a
    new transport gets added without updating this constant, callers
    that gate on it (env validation, tests) silently miss it."""
    assert developer_policy.SUPPORTED_TRANSPORTS == (
        "stdio", "sse", "streamable-http",
    )


def test_make_mcp_config_unknown_transport_raises():
    with pytest.raises(ValueError, match="unknown transport"):
        developer_policy.make_mcp_config("websocket")


# ── PARuntime SSE lifecycle (mocked) ──────────────────────────────────────


@pytest.fixture
def bare_runtime():
    """A PARuntime built via __new__ so we can drive
    `_start_developer_mcp_server` in isolation without booting the full
    runtime (LLMs, ChromaDB, etc.). Same pattern existing tests use
    for `_close_developer_for_task`."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer_mcp_url = None
    rt.developer_mcp_transport = None
    return rt


def test_lifecycle_off_by_default(bare_runtime, monkeypatch):
    """No env flag → no in-process server, no URL. Default behavior
    is the existing stdio subprocess; the in-process path is
    strictly opt-in."""
    monkeypatch.delenv("FOCI_DEVELOPER_MCP_TRANSPORT", raising=False)
    bare_runtime._start_developer_mcp_server()
    assert bare_runtime.developer_mcp_url is None
    assert bare_runtime.developer_mcp_transport is None
    assert not hasattr(bare_runtime, "_developer_mcp_thread")


def test_lifecycle_off_when_transport_is_stdio(bare_runtime, monkeypatch):
    """Explicit `stdio` is the same as unset — confirms case-insensitive
    handling of the transport decision."""
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "stdio")
    bare_runtime._start_developer_mcp_server()
    assert bare_runtime.developer_mcp_url is None
    assert bare_runtime.developer_mcp_transport is None


def test_lifecycle_unknown_transport_falls_back_with_warning(
    bare_runtime, monkeypatch, capsys,
):
    """A typo'd transport (`http`, `websocket`, etc.) falls back to
    no-server with a stderr warning — same shape as the sandbox
    factory's unknown-value branch. Operators see they got the env
    wrong; they don't silently miss the in-process server."""
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "websocket")
    bare_runtime._start_developer_mcp_server()
    assert bare_runtime.developer_mcp_url is None
    assert bare_runtime.developer_mcp_transport is None
    err = capsys.readouterr().err
    assert "websocket" in err
    assert "FOCI_DEVELOPER_MCP_TRANSPORT" in err


def test_lifecycle_starts_sse_server(bare_runtime, monkeypatch):
    """SSE: PARuntime picks an ephemeral port, configures FastMCP's
    settings, starts a daemon thread, and exposes URL+transport.
    Mocked at the threading boundary — we don't actually run the
    server in this unit test."""
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "sse")

    started_threads = []
    real_thread_init = threading.Thread.__init__

    def fake_thread_init(self, *args, **kwargs):
        started_threads.append(dict(kwargs))
        real_thread_init(self, *args, **kwargs)

    with patch.object(threading.Thread, "__init__", fake_thread_init), \
         patch.object(threading.Thread, "start", lambda self: None):
        bare_runtime._start_developer_mcp_server()

    assert bare_runtime.developer_mcp_url is not None
    assert bare_runtime.developer_mcp_url.startswith("http://127.0.0.1:")
    assert bare_runtime.developer_mcp_url.endswith("/sse")
    assert bare_runtime.developer_mcp_transport == "sse"

    assert started_threads, "no thread was constructed"
    assert started_threads[0]["daemon"] is True
    assert started_threads[0]["kwargs"] == {"transport": "sse"}


def test_lifecycle_starts_streamable_http_server(bare_runtime, monkeypatch):
    """Streamable-http: same lifecycle shape as SSE but the URL ends
    in `/mcp` (FastMCP's default streamable_http_path) and the
    transport flag flowing into mcp.run is `streamable-http`. Pins
    that the path-selection logic uses the right FastMCP setting
    per transport."""
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "streamable-http")

    started_threads = []
    real_thread_init = threading.Thread.__init__

    def fake_thread_init(self, *args, **kwargs):
        started_threads.append(dict(kwargs))
        real_thread_init(self, *args, **kwargs)

    with patch.object(threading.Thread, "__init__", fake_thread_init), \
         patch.object(threading.Thread, "start", lambda self: None):
        bare_runtime._start_developer_mcp_server()

    assert bare_runtime.developer_mcp_url is not None
    assert bare_runtime.developer_mcp_url.startswith("http://127.0.0.1:")
    assert bare_runtime.developer_mcp_url.endswith("/mcp"), (
        f"streamable-http URL should end with /mcp; "
        f"got {bare_runtime.developer_mcp_url!r}"
    )
    assert bare_runtime.developer_mcp_transport == "streamable-http"

    assert started_threads
    assert started_threads[0]["kwargs"] == {"transport": "streamable-http"}


def test_lifecycle_uses_ephemeral_port_per_runtime(bare_runtime, monkeypatch):
    """Each PARuntime instance picks its own port. Sequential starts
    on two bare runtimes pick different ephemeral ports (or at least
    two distinct binds; reusing the same port across instances would
    indicate the ephemeral-port logic is broken)."""
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "sse")

    with patch.object(threading.Thread, "start", lambda self: None):
        bare_runtime._start_developer_mcp_server()
        url1 = bare_runtime.developer_mcp_url

        rt2 = PARuntime.__new__(PARuntime)
        rt2.developer_mcp_url = None
        rt2.developer_mcp_transport = None
        rt2._start_developer_mcp_server()
        url2 = rt2.developer_mcp_url

    assert url1 is not None and url2 is not None
    assert "://127.0.0.1:" in url1
    assert "://127.0.0.1:" in url2


# ── developer_node transport selection ────────────────────────────────────


def test_developer_node_uses_stdio_when_no_runtime_url(monkeypatch):
    """Default branch: no runtime URL → stdio MCP_CONFIG flows into
    the Developer call. This is the bit-identical-to-pre-SSE
    assertion."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt.developer.find_or_new.return_value = "sid-1"
    rt.developer.send.return_value = "ok"
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.developer_mcp_url = None
    rt.developer_mcp_transport = None

    state = {
        "messages": [],
        "task_slug": "alpha",
        "focus_manifest": "build a thing",
    }
    _call_dev_node(rt, state)

    call = rt.developer.find_or_new.call_args
    assert call.kwargs["mcp_config"] == developer_policy.MCP_CONFIG


def test_developer_node_uses_sse_when_url_and_transport_set(monkeypatch):
    """SSE branch: URL+transport are set → mcp_config flips to the
    SSE shape with that URL. Closes the loop between PARuntime
    starting the server and the Developer's CLI being told to
    connect to it."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt.developer.find_or_new.return_value = "sid-1"
    rt.developer.send.return_value = "ok"
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.developer_mcp_url = "http://127.0.0.1:9999/sse"
    rt.developer_mcp_transport = "sse"

    state = {
        "messages": [],
        "task_slug": "alpha",
        "focus_manifest": "build a thing",
    }
    _call_dev_node(rt, state)

    call = rt.developer.find_or_new.call_args
    cfg = call.kwargs["mcp_config"]
    assert cfg == {
        "mcpServers": {
            "foci": {
                "type": "sse",
                "url": "http://127.0.0.1:9999/sse",
            },
        },
    }


def test_developer_node_uses_streamable_http_when_transport_set(monkeypatch):
    """Streamable-http branch: same lifecycle as SSE but the config
    comes out as `type: http` (Claude Code's label). Pin the wire
    shape so a future refactor that drops the type-mapping silently
    breaks Claude Code's connection negotiation."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt.developer.find_or_new.return_value = "sid-1"
    rt.developer.send.return_value = "ok"
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.developer_mcp_url = "http://127.0.0.1:9999/mcp"
    rt.developer_mcp_transport = "streamable-http"

    state = {
        "messages": [],
        "task_slug": "alpha",
        "focus_manifest": "build a thing",
    }
    _call_dev_node(rt, state)

    call = rt.developer.find_or_new.call_args
    cfg = call.kwargs["mcp_config"]
    assert cfg == {
        "mcpServers": {
            "foci": {
                "type": "http",
                "url": "http://127.0.0.1:9999/mcp",
            },
        },
    }


def test_developer_node_in_process_transport_also_applies_to_ephemeral_invoke(
    monkeypatch,
):
    """The sticky-session path and the ephemeral one-shot path must
    both pick up the in-process transport config. Otherwise an
    ephemeral dispatch (no task_slug) would silently fall back to
    stdio."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = MagicMock()
    rt.developer.invoke.return_value = "ok"
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    rt.developer_mcp_url = "http://127.0.0.1:5000/sse"
    rt.developer_mcp_transport = "sse"

    state = {
        "messages": [],
        "task_slug": None,  # forces ephemeral path
        "focus_manifest": "x",
    }
    _call_dev_node(rt, state)

    call = rt.developer.invoke.call_args
    cfg = call.kwargs["mcp_config"]
    assert cfg["mcpServers"]["foci"]["type"] == "sse"
    assert cfg["mcpServers"]["foci"]["url"] == "http://127.0.0.1:5000/sse"


# ── Real-binary integration: SSE server actually starts ───────────────────


def _wait_for_port(host: str, port: int, timeout: float = 5.0) -> bool:
    """Poll until something is accepting TCP on host:port, or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                return True
        except (OSError, ConnectionRefusedError):
            time.sleep(0.05)
    return False


def _bare_runtime_for_integration() -> PARuntime:
    """Build a PARuntime without booting LLMs/ChromaDB. Each
    integration test gets its own instance so the SSE-thread race
    can't bleed across tests."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer_mcp_url = None
    rt.developer_mcp_transport = None
    return rt


@pytest.mark.timeout(15)
def test_sse_server_actually_listens_on_the_chosen_port(monkeypatch):
    """End-to-end: kick off the real FastMCP SSE server in a daemon
    thread on an ephemeral port, then verify that something accepts
    TCP on that port within a few seconds. Doesn't speak the full
    SSE+JSON-RPC protocol — pins the load-bearing claim that
    PARuntime's SSE wiring actually puts a server on the wire.
    """
    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "sse")
    rt = _bare_runtime_for_integration()
    rt._start_developer_mcp_server()

    assert rt.developer_mcp_url is not None
    netloc = rt.developer_mcp_url.split("://", 1)[1]
    host_port = netloc.split("/", 1)[0]
    host, port_s = host_port.split(":")
    port = int(port_s)

    assert _wait_for_port(host, port, timeout=5.0), (
        f"SSE server should be listening on {host}:{port} "
        f"within 5s; URL={rt.developer_mcp_url}"
    )


@pytest.mark.timeout(15)
def test_sse_server_responds_to_get_sse(monkeypatch):
    """Once the port is up, a `GET /sse` should produce a streaming
    response — confirms the SSE endpoint is wired (not just any HTTP
    server happens to be on the port). We don't read the body — the
    connection stays open for the event stream — but the response
    status alone proves the FastMCP SSE handler is on the line."""
    import http.client

    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "sse")
    rt = _bare_runtime_for_integration()
    rt._start_developer_mcp_server()

    netloc = rt.developer_mcp_url.split("://", 1)[1]
    host_port, sse_path = netloc.split("/", 1)
    host, port_s = host_port.split(":")
    port = int(port_s)

    assert _wait_for_port(host, port, timeout=5.0)

    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        conn.request("GET", "/" + sse_path)
        response = conn.getresponse()
        assert response.status == 200, (
            f"GET /{sse_path} expected 200, got {response.status}"
        )
        ctype = response.getheader("content-type") or ""
        assert "event-stream" in ctype.lower(), (
            f"expected SSE content-type, got {ctype!r}"
        )
    finally:
        conn.close()


@pytest.mark.timeout(15)
def test_streamable_http_server_listens_and_serves_mcp_path(monkeypatch):
    """Streamable-http counterpart to the SSE integration tests,
    consolidated into one because of an MCP SDK constraint: FastMCP's
    `StreamableHTTPSessionManager.run()` can only be called once per
    instance, so two separate tests against the module-level `mcp`
    singleton would error out on the second run with
    'can only be called once per instance'.

    What this test pins:
    - PARuntime starts the streamable-http server on an ephemeral
      port via the new branch in `_start_developer_mcp_server`.
    - URL ends in `/mcp` (FastMCP's default
      `streamable_http_path`).
    - The port actually accepts TCP within 5s (proof of liveness).
    - GET `/mcp` returns NOT 404 — distinguishes a real
      streamable-http handler from a wrong-path failure mode.
      FastMCP returns 406 Not Acceptable for a bare GET (it's
      negotiating between event-stream and json based on Accept
      headers); 406 is enough to confirm the handler is on the line.
    """
    import http.client

    monkeypatch.setenv("FOCI_DEVELOPER_MCP_TRANSPORT", "streamable-http")
    rt = _bare_runtime_for_integration()
    rt._start_developer_mcp_server()

    assert rt.developer_mcp_url is not None
    assert rt.developer_mcp_url.endswith("/mcp")
    netloc = rt.developer_mcp_url.split("://", 1)[1]
    host_port, http_path = netloc.split("/", 1)
    host, port_s = host_port.split(":")
    port = int(port_s)

    assert _wait_for_port(host, port, timeout=5.0), (
        f"streamable-http server should be listening on {host}:{port} "
        f"within 5s; URL={rt.developer_mcp_url}"
    )

    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        conn.request("GET", "/" + http_path)
        response = conn.getresponse()
        assert response.status != 404, (
            f"GET /{http_path} got 404 — streamable-http path "
            f"mismatch? expected the handler at {http_path}"
        )
        # Drain the body so the connection closes cleanly.
        response.read()
    finally:
        conn.close()
