"""Shared SSRF helpers for A2A URL validation.

Originally lived in `src/runtime/developer_mcp_server.py` (PR #458),
extracted here so `src/agents/a2a_backend.py` can call the same helper
at request-time (defense-in-depth IP-pin + redirect block, PR follow-up
to #458).

`developer_mcp_server` re-exports `_ssrf_check_a2a_url`,
`_resolve_to_ips`, `_is_local_or_private`, `_IPAddress`, and
`_ALLOWED_A2A_SCHEMES` from this module so existing tests and any
external callers that grew to use those names keep working.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import List, Optional, Union
from urllib.parse import urlparse


_IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
_ALLOWED_A2A_SCHEMES: tuple = ("http", "https")


def _redact_userinfo(a2a_url: str) -> str:
    """Strip `user:password@` from a URL for safe logging.

    SSRF refusal messages are surfaced through `A2ABackendError` and
    propagate to logs, agent transcripts, and (potentially) peer
    responses. Embedding the raw URL — which may carry HTTP basic-auth
    or token-shaped credentials in the userinfo component — would leak
    those credentials wherever the error lands. Reformat the URL with
    a `***@` placeholder when userinfo is present.

    Falls back to the original string if `urlparse` can't break it
    apart (mirrors the helpers' "best-effort logging, never raise"
    posture on malformed input).
    """
    try:
        parsed = urlparse(a2a_url)
    except (ValueError, TypeError):
        return a2a_url
    # `parsed.username`/`parsed.password` are the userinfo halves; if
    # both are None there's no userinfo to scrub.
    if parsed.username is None and parsed.password is None:
        return a2a_url
    host = parsed.hostname or ""
    netloc = "***@" + host
    if parsed.port is not None:
        netloc += f":{parsed.port}"
    return parsed._replace(netloc=netloc).geturl()


def _resolve_to_ips(host: str) -> List[_IPAddress]:
    """Return every IP `host` resolves to, plus the literal if it parses
    as one.

    Returns an empty list if the host can't be resolved AND isn't an IP
    literal — the caller decides what to do with that ambiguity. We
    deliberately do NOT swallow the resolution failure into "treat as
    public" here; the SSRF guard treats unresolvable hosts as suspicious
    too, since an attacker could rely on resolution failing in our env
    but succeeding behind the firewall. (DNS-rebinding attacks where
    a name resolves to mixed public+private records are also caught:
    we check every record returned and refuse if ANY is private.)
    """
    addrs: List[_IPAddress] = []
    try:
        addrs.append(ipaddress.ip_address(host))
        return addrs  # IP literal — no DNS step needed.
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return addrs
    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0]
        # IPv6 addresses can come back with a zone id ("fe80::1%en0")
        # which `ip_address` rejects; strip it before parsing.
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        try:
            addrs.append(ipaddress.ip_address(ip_str))
        except ValueError:
            continue
    return addrs


def _is_local_or_private(ip: _IPAddress) -> bool:
    """True if `ip` falls in any range an SSRF guard should refuse.

    Covers the user-stated set (127/8, 10/8, 172.16/12, 192.168/16,
    169.254/16, ::1, fc00::/7, fe80::/10) plus the rest of what
    `ipaddress` flags as private/unspecified/multicast — those are
    equally dangerous as exfil vectors (e.g. 0.0.0.0 binds the local
    machine; 224.0.0.0/4 is multicast).
    """
    return (
        ip.is_private  # RFC1918 + ULA + ip_address's other "internal" set
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    )


def _ssrf_check_a2a_url(a2a_url: str, allow_local: bool) -> Optional[str]:
    """Return an error string if `a2a_url`'s host should be refused.

    Thin wrapper around `_ssrf_check_and_resolve_a2a_url` for the
    spawn-time call site that doesn't care about the resolved IPs.
    See that function's docstring for the full contract.
    """
    err, _addrs = _ssrf_check_and_resolve_a2a_url(
        a2a_url, allow_local=allow_local,
    )
    return err


def _ssrf_check_and_resolve_a2a_url(
    a2a_url: str, allow_local: bool,
) -> "tuple[Optional[str], List[_IPAddress]]":
    """Same gates as `_ssrf_check_a2a_url`, plus returns the resolved
    IPs so a single DNS lookup can drive both validation and IP-pinning
    at the connect step.

    Returns `(error_or_None, addrs)`. `addrs` is the list of IPs the
    host resolved to (or the literal if the host parses as one), and
    is empty only when the host couldn't be resolved at all OR when
    the URL was rejected before resolution (parse / scheme / no-host).

    Order of gates:
    1. Parse + scheme (always enforced — file:// is never an A2A peer).
    2. Host present (always enforced).
    3. DNS resolution + IP-range check (skipped under allow_local).

    Defense-in-depth coupling: the per-request hook in
    `src/agents/a2a_backend.py` calls this once per outgoing request
    and stashes `addrs[0]` into `request.extensions["_ssrf_pinned_ip"]`.
    `_SSRFGuardedTransport` then rewrites `request.url.host` to that
    pre-validated IP literal — so the actual TCP connect uses the IP
    we *validated*, not whatever DNS happens to return at connect
    time. Together they close the DNS-rebind TOCTOU that exists
    between the spawn-time guard and the connect.
    """
    # Always redact userinfo before formatting into error messages —
    # these messages are surfaced via A2ABackendError into logs,
    # transcripts, and potentially peer-visible responses, and the raw
    # URL may carry basic-auth credentials.
    safe_url = _redact_userinfo(a2a_url)
    try:
        parsed = urlparse(a2a_url)
    except (ValueError, TypeError) as e:
        return f"could not parse a2a_url={safe_url!r}: {e}", []
    if parsed.scheme not in _ALLOWED_A2A_SCHEMES:
        return (
            f"refusing a2a_url={safe_url!r}: scheme {parsed.scheme!r} "
            f"not in {_ALLOWED_A2A_SCHEMES}. A2A peers must be reached "
            f"over HTTP(S)."
        ), []
    host = parsed.hostname
    if not host:
        return f"refusing a2a_url={safe_url!r}: no host component", []
    # Resolve once. We need the addrs both for the IP-range check
    # below AND for the pinning transport — separating those into two
    # calls would re-open the DNS-rebind window between them.
    addrs = _resolve_to_ips(host)
    if allow_local:
        # Scheme + host gates have already passed; allow_local relaxes
        # ONLY the IP-range check. Return the addrs so callers that
        # want to pin (even for loopback) can do so.
        return None, addrs
    override_hint = (
        "Pass allow_local=True to override (e.g. for local development)."
    )
    if not addrs:
        return (
            f"refusing a2a_url={safe_url!r}: host {host!r} did not resolve "
            f"to any IP address. {override_hint}"
        ), []
    bad = [ip for ip in addrs if _is_local_or_private(ip)]
    if bad:
        return (
            f"refusing a2a_url={safe_url!r}: host {host!r} resolves to "
            f"private/loopback/link-local address(es) {[str(ip) for ip in bad]}. "
            f"{override_hint}"
        ), addrs
    return None, addrs
