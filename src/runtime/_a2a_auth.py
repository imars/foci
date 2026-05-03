# src/runtime/_a2a_auth.py
"""Bearer-token authentication middleware for the A2A Developer server.

Two flavours of bearer auth share one middleware:
1. A static token compared with `hmac.compare_digest` (the original
   shape — `--bearer-token` / `--bearer-token-env`).
2. An OAuth2 / OIDC JWT validated against an issuer + audience and a
   JWKS pulled from a discovery doc (`_a2a_oauth.JWTValidator`).

Both arrive on the wire as `Authorization: Bearer <…>`. The middleware
parses the header once, then tries each configured validator in
turn — any-of acceptance, so an operator can wire BOTH (e.g. a static
token for ops scripts and OAuth2 for human users) and clients pick
whichever scheme they support.

mTLS is deliberately out of scope — different deployment shape (cert
provisioning, transport-level config), separate follow-up.

Wire shape:
- The agent card advertises `security_schemes` for whichever schemes
  are configured (HTTP-Bearer, OAuth2, OpenIdConnect) plus
  `security_requirements` listing each as a separate any-of
  alternative.
- The well-known agent-card endpoint (`/.well-known/agent-card.json`)
  stays public — clients need to read it before they know how to
  authenticate.
- Every other route requires a matching token; a missing/wrong/
  invalid token yields 401 with a `WWW-Authenticate: Bearer` header.

Tokens are compared with `hmac.compare_digest` so a slow attacker
with response-time observability can't recover the static token
byte-by-byte. JWT validation goes through PyJWT; the timing of "is
this signature valid" is not a leak vector under standard OAuth2
threat models (the secret stays at the IdP).
"""

from __future__ import annotations

import hmac
import logging
from typing import Iterable, Mapping, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from src.runtime._a2a_oauth import JWTValidator


logger = logging.getLogger(__name__)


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
    """Reject requests to non-public paths whose bearer token isn't
    accepted by any configured validator.

    Composition: any-of. A static token AND a JWT validator can both
    be configured; the request is accepted if either matches. This
    matters because OAuth2 + a per-process static "ops token" is a
    common operator pattern — emergency access / health probes that
    don't speak OAuth2.

    Installed only when at least one validator is configured; if both
    are None the middleware isn't wired at all so test harnesses keep
    their existing zero-friction setup.
    """

    def __init__(
        self,
        app,
        *,
        static_token: Optional[str] = None,
        jwt_validator: Optional[JWTValidator] = None,
        public_paths: Mapping[str, Iterable[str]] = _PUBLIC_PATHS,
    ) -> None:
        if static_token is None and jwt_validator is None:
            raise ValueError(
                "BearerAuthMiddleware requires at least one of "
                "static_token or jwt_validator — wiring with neither "
                "would silently let every request through."
            )
        super().__init__(app)
        self._static_token = static_token
        self._jwt_validator = jwt_validator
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

        # Static token check first (constant-time, no I/O). If it
        # matches the request goes through without paying for a JWKS
        # cache lookup.
        if self._static_token is not None:
            # `compare_digest` requires equal-length bytes-likes;
            # encoding to UTF-8 and comparing as bytes avoids a length-
            # leak from str comparison (CPython's str eq short-circuits
            # on length, leaking whether the wrong-token attempt got
            # the token length right).
            if hmac.compare_digest(
                provided.encode("utf-8"),
                self._static_token.encode("utf-8"),
            ):
                return await call_next(request)

        # JWT validation second (issues outbound HTTP on JWKS-cache
        # miss). Any non-None return means "rejected".
        if self._jwt_validator is not None:
            err = await self._jwt_validator.validate(provided)
            if err is None:
                return await call_next(request)
            # Log the precise failure once so an operator chasing a
            # 401 can see WHY without the failure leaking onto the
            # wire (the response body keeps its uniform message so
            # an attacker can't probe-and-distinguish).
            logger.info(
                "BearerAuthMiddleware rejected JWT: %s "
                "(client=%s path=%s)",
                err,
                request.client.host if request.client else "?",
                request.url.path,
            )

        return _unauthorized("invalid bearer token")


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
