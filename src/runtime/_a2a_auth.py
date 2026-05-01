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
from typing import Iterable, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response


#: Paths that bypass auth. The well-known agent-card endpoint MUST stay
#: public — clients fetch it to discover that auth is required in the
#: first place. Keep this list short and explicit; anything outside
#: requires a valid bearer token.
_PUBLIC_PATHS: frozenset[str] = frozenset({
    "/.well-known/agent-card.json",
})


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
        public_paths: Iterable[str] = _PUBLIC_PATHS,
    ) -> None:
        super().__init__(app)
        self._token = token
        self._public = frozenset(public_paths)

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in self._public:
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
    scheme, empty token). Case-insensitive on the scheme name per
    RFC 6750. Strips one space after the scheme and rejects extra
    whitespace runs — a `Bearer  x` with two spaces is a malformed
    client, not an attack we care to accommodate.
    """
    if not header_value:
        return None
    parts = header_value.split(" ", 1)
    if len(parts) != 2:
        return None
    scheme, token = parts
    if scheme.lower() != "bearer":
        return None
    token = token.strip()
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
