"""IP-pinning + SSRF re-validating httpx transport.

Originally lived in `src/agents/a2a_backend.py` (PR #463). Lifted here
so `src/runtime/_a2a_push.py` can wire the same defense onto outbound
push-notification webhook POSTs without flipping the runtime → agents
layering. `a2a_backend.py` now re-imports `_SSRF_PINNED_IP_EXT_KEY`
and `_SSRFGuardedTransport` from this module.

The `error_factory` constructor argument lets each caller raise its
own exception type when the SSRF guard refuses a URL — `a2a_backend`
raises `A2ABackendError`, the push sender raises
`PushNotificationSSRFError`. Both wrap the same SSRF helper output.
"""

from __future__ import annotations

import asyncio
import ipaddress
from typing import Any, Callable

from src.runtime._ssrf import _ssrf_check_and_resolve_a2a_url


#: Key under which the per-request hook stashes the IP literal it
#: resolved + validated. `_SSRFGuardedTransport` pops the value and
#: rewrites `request.url.host` to it, so the actual TCP connect uses
#: the *validated* IP — not whatever DNS happens to return at connect
#: time. Single-resolve sequencing is what closes the DNS-rebind TOCTOU
#: between the hook's check and the transport's pin.
_SSRF_PINNED_IP_EXT_KEY = "_ssrf_pinned_ip"


class _SSRFGuardedTransport:
    """Wrap an inner httpx transport with SSRF re-validation + IP
    pinning, closing two defense-in-depth gaps that a spawn-time-only
    SSRF check leaves open:

    1. **DNS-rebind TOCTOU**. The spawn-time `_ssrf_check_a2a_url`
       resolves the host once via `socket.getaddrinfo`. By the time
       httpx connects, an attacker controlling the host's DNS (with
       a short TTL) can return a private IP. This transport resolves
       the host itself (using the same `_resolve_to_ips` helper that
       the spawn-time gate used), pins `request.url.host` to the
       first resolved IP literal, and lets httpx connect to that IP
       directly. The `Host:` header keeps the original hostname for
       vhosting; the `sni_hostname` extension keeps TLS cert
       validation pointed at the original hostname.

    2. **Redirect bypass**. Even with `follow_redirects=False`, an SDK
       that implements its own follow loop could chase a 3xx to
       `http://169.254.169.254/...`. Re-running the SSRF check on
       every outgoing request catches that — the request is refused
       before the inner transport sees it.

    `error_factory` lets the caller plug in their own exception type
    so SSRF refusals raise something domain-appropriate (rather than
    leaking a transport-internal error class up the stack).

    Subclassing isn't strictly necessary (we only delegate to the
    inner transport's `handle_async_request` and `aclose`); we just
    duck-type `httpx.AsyncBaseTransport` so the wrapper itself stays
    importable when httpx is missing.
    """

    def __init__(
        self,
        inner: Any,
        *,
        allow_local: bool,
        error_factory: Callable[[str], BaseException],
    ):
        self._inner = inner
        self._allow_local = allow_local
        self._error_factory = error_factory

    # `httpx.AsyncClient.__aenter__` calls `await self._transport.__aenter__()`
    # — so a transport must support the async context-manager protocol.
    # `httpx.AsyncBaseTransport`'s default impl just returns self / awaits
    # `aclose`; we duck-type the same shape here to keep httpx import
    # lazy at the call site.
    async def __aenter__(self) -> "_SSRFGuardedTransport":
        if hasattr(self._inner, "__aenter__"):
            await self._inner.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if hasattr(self._inner, "__aexit__"):
            await self._inner.__aexit__(exc_type, exc_value, traceback)
        else:
            await self.aclose()

    async def handle_async_request(self, request: Any) -> Any:
        # Prefer a pin already produced by the per-request hook (the
        # production path). Falling back to a self-resolve covers two
        # edge cases: (a) the transport is constructed standalone
        # without the hook (e.g. unit tests of the transport itself,
        # and the push-notification path which has no hook); (b) some
        # SDK layer re-dispatches a redirect target through the
        # transport without re-running event_hooks.
        pinned_ip = request.extensions.pop(_SSRF_PINNED_IP_EXT_KEY, None)
        original_host = request.url.host
        # Capture the port as it appears in the URL so we can rebuild
        # an explicit Host header (host[:port]) that survives the URL
        # rewrite. httpx today populates Host from URL.host at Request
        # build time — before this transport runs — but that's an
        # internal contract, not a guarantee. Setting the header
        # ourselves makes the contract explicit and immune to a future
        # httpx version that regenerates Host at send time.
        original_port = request.url.port

        if pinned_ip is None:
            # Self-validate + resolve in a single DNS lookup so
            # standalone use of the transport still closes the
            # rebind window inside this method. `getaddrinfo` is sync
            # — same async-loop concern as the per-request hook —
            # so dispatch via to_thread to keep the event loop free.
            err, addrs = await asyncio.to_thread(
                _ssrf_check_and_resolve_a2a_url,
                str(request.url),
                allow_local=self._allow_local,
            )
            if err is not None:
                raise self._error_factory(
                    f"a2a request refused by SSRF guard: {err}"
                )
            # Skip pinning for IP-literal hosts (no DNS to rebind on)
            # and for empty addrs (allow_local'd through an
            # unresolvable host — let the inner transport's connect-
            # failure path handle it).
            if original_host and addrs:
                try:
                    ipaddress.ip_address(original_host)
                except ValueError:
                    pinned_ip = str(addrs[0])

        if pinned_ip is not None and original_host is not None:
            request.url = request.url.copy_with(host=pinned_ip)
            # Override SNI so TLS cert validation uses the original
            # hostname (not the IP literal we just put in the URL).
            # `httpcore` reads `extensions["sni_hostname"]` and falls
            # back to URL.host if absent.
            request.extensions["sni_hostname"] = original_host
            # Set the Host header explicitly to the original hostname
            # so the remote sees the correct vhost regardless of
            # httpx's internal Host-header semantics. Without this
            # we'd be relying on the implementation detail that httpx
            # populates Host at Request build time before transports
            # run; future versions could regenerate it from URL.host
            # (now the IP literal) and silently break vhosting on the
            # peer side.
            host_header = original_host
            if original_port is not None:
                host_header = f"{original_host}:{original_port}"
            request.headers["Host"] = host_header
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()
