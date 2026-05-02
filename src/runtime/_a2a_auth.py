# src/runtime/_a2a_auth.py
"""Bearer-token authentication middleware for the A2A Developer server.

Lives next to `_ssrf.py` to keep cross-cutting safety helpers in one
place (mirrors the pattern flagged in the PR brief). The module is
intentionally narrow — only HTTP Bearer support — because OAuth2 /
OIDC / mTLS need different SDK plumbing and security review; punt
those to a follow-up.

Wire shape:
- The agent card advertises `security_schemes={"bearer": HTTPAuth…}`
  + `security_requirements=[{"bearer": []}]` so a conformant client
  knows to send `Authorization: Bearer <token>` on every JSON-RPC
  request.
- The well-known agent-card endpoint (`/.well-known/agent-card.json`)
  stays public — clients need to read it before they know how to
  authenticate.
- Every other route requires a matching token; a missing/wrong token
  yields 401 with a `WWW-Authenticate: Bearer` header.

Tokens are compared with `hmac.compare_digest` so a slow attacker
with response-time observability can't recover the token byte-by-byte.
"""

from __future__ import annotations

import hmac
from typing import Iterable, Mapping, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


#: Method-scoped paths that bypass auth. The well-known agent-card
#: endpoint MUST stay public on GET (and HEAD for cache probes) —
#: clients fetch it to discover that auth is required in the first
#: place. Anything else (POST/PUT/DELETE/PATCH on the same path, or
#: any method on a different path) flows through the bearer check.
#: Add an entry here ONLY for endpoints that must be reachable BEFORE
#: the client knows the token (i.e. discovery / well-known URIs);
#: never bypass auth for any endpoint that handles session data.
_PUBLIC_PATHS: Mapping[str, frozenset[str]] = {
    "/.well-known/agent-card.json": frozenset({"GET", "HEAD"}),
}


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Reject requests to non-public paths that lack a matching bearer
    token. Installed only when `build_app(bearer_token=...)` is set;
    when no token is configured the middleware isn't wired at all so
    test harnesses keep their existing zero-friction setup.
    """

    def __init__(
        self,
        app,
        *,
        token: str,
        public_paths: Mapping[str, Iterable[str]] = _PUBLIC_PATHS,
    ) -> None:
        super().__init__(app)
        self._token = token
        self._public: Mapping[str, frozenset[str]] = {
            path: frozenset(methods) for path, methods in public_paths.items()
        }

    async def dispatch(self, request: Request, call_next) -> Response:
        allowed_methods = self._public.get(request.url.path)
        if allowed_methods is not None and request.method in allowed_methods:
            return await call_next(request)

        provided = _extract_bearer(request.headers.get("authorization"))
        if provided is None:
            return _unauthorized("missing or malformed Authorization header")
        # `compare_digest` requires equal-length bytes-likes; encoding to
        # UTF-8 and comparing as bytes avoids a length-leak from str
        # comparison (CPython's str eq short-circuits on length, leaking
        # whether the wrong-token attempt got the token length right).
        if not hmac.compare_digest(
            provided.encode("utf-8"), self._token.encode("utf-8"),
        ):
            return _unauthorized("invalid bearer token")
        return await call_next(request)


def _extract_bearer(header_value: Optional[str]) -> Optional[str]:
    """Pull `<token>` out of an `Authorization: Bearer <token>` header.

    Returns None for any shape we don't accept (missing header, wrong
    scheme, empty token, or extra whitespace). Case-insensitive on the
    scheme name per RFC 6750. Requires exactly one ASCII space between
    `Bearer` and the token; `Bearer  x` (double space), `Bearer x ` /
    ` Bearer x` (leading/trailing whitespace), or `Bearer x y` (token
    containing whitespace) all return None — these are malformed
    clients, not requests we accommodate. Returning the trimmed form
    would silently accept variants and weaken the constant-time
    comparison guarantee against the configured token.
    """
    if not header_value:
        return None
    # RFC 6750: "Bearer" SP token68. token68 is `[A-Za-z0-9._~+/-]+=*`
    # — no whitespace. We accept the more permissive "any non-empty
    # non-whitespace token" since the actual comparison is constant-
    # time against the configured value. The strict shape gate is
    # what matters: leading/trailing whitespace and multi-space runs
    # are all rejected here so the only thing that varies between a
    # valid request and a near-miss is the token bytes themselves.
    if header_value != header_value.strip():
        return None
    parts = header_value.split(" ")
    if len(parts) != 2:
        return None
    scheme, token = parts
    if scheme.lower() != "bearer":
        return None
    if not token:
        return None
    return token


def _unauthorized(reason: str) -> Response:
    """Build the 401 response. The WWW-Authenticate header tells RFC-
    compliant clients which scheme to retry with, and is what the A2A
    spec's security-scheme advertisement implies on the server side."""
    return JSONResponse(
        {"error": "unauthorized", "detail": reason},
        status_code=401,
        headers={"WWW-Authenticate": 'Bearer realm="foci-developer-a2a"'},
    )
