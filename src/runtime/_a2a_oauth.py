# src/runtime/_a2a_oauth.py
"""OAuth2 / OIDC bearer-JWT validation for the A2A Developer server.

Companion to `_a2a_auth.py`'s static-token path. The bearer-auth PR
(`c1c277d`) explicitly punted these schemes; this module closes the
OAuth2 + OIDC slice. mTLS stays out — different deployment shape
(cert provisioning + transport-level config), separate follow-up.

Wire shape on each request:

    Authorization: Bearer <jwt>

`<jwt>` is an RS256/ES256 JWS. The validator:

1. Parses the unverified header to get `kid`.
2. Looks up the matching key in a JWKS pulled from one of:
   - a static `JWKS` JSON file (`OAuth2Config.jwks_path`)
   - a remote JWKS URL (`OAuth2Config.jwks_url`)
   - the `jwks_uri` value advertised by an OIDC discovery doc
     (`OIDCConfig.discovery_url`)
3. Verifies the JWS signature against that key.
4. Validates `iss` (issuer URL), `aud` (audience), and time claims
   (`exp`, `nbf`) with a small clock-skew tolerance (60s).

JWKS responses (and the OIDC discovery doc) are cached with a 5-min
TTL. Re-fetching on every request would be a DoS vector — an attacker
who can drop a few requests can starve the validator of keys, and the
key endpoint is typically a separate service that wasn't sized for
agent-card request volume.

Key selection:

- A token with `kid` set picks the matching JWK by `kid` (the common
  case — most IdPs rotate keys and stamp a kid on every token).
- A token with no `kid` is accepted ONLY when the JWKS contains
  exactly one key. Otherwise it's rejected — silently picking the
  first key would let an attacker who knows the IdP's old (rotated-
  out but still-listed) signing key forge tokens that validate.

`HTTP_TIMEOUT_SECONDS` is small (5s) because the JWKS / discovery
fetch happens inline on a request that has its own latency budget;
a slow IdP shouldn't block the agent server's request loop. Test
mounts use ASGI transports so the timeout doesn't fire there.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import jwt
from jwt import PyJWK


logger = logging.getLogger(__name__)


#: Default TTL for JWKS / OIDC-discovery responses. 5 minutes mirrors
#: typical IdP key-rotation grace windows: long enough that a healthy
#: validator doesn't hammer the JWKS endpoint, short enough that a
#: rotated-out key stops being trusted within ~5 min of removal.
DEFAULT_CACHE_TTL_SECONDS: float = 300.0

#: Clock-skew tolerance applied to `exp` and `nbf` validation. Real
#: clients drift; refusing a token because its `exp` was 200ms ago is
#: noise. RFC 7519 doesn't mandate a value but 60s is a common floor
#: across IdPs (Auth0, Okta, Cognito).
DEFAULT_CLOCK_SKEW_SECONDS: int = 60

#: Algorithms we accept. `none` is excluded by construction (PyJWT
#: refuses to verify it without explicit opt-in). RS* + ES* + PS*
#: cover every major IdP; HS256 is intentionally absent — symmetric
#: keys don't fit the JWKS distribution model and would weaken the
#: deployment shape. PSS variants (`PS256`/`PS384`/`PS512`) are
#: required because Auth0 and Okta increasingly default to RSA-PSS
#: for newly provisioned tenants — without them, operators on those
#: IdPs hit "The specified alg value is not allowed" on every request.
DEFAULT_ALGORITHMS: tuple[str, ...] = (
    "RS256", "RS384", "RS512",
    "PS256", "PS384", "PS512",
    "ES256", "ES384",
)

#: Per-fetch timeout for outbound JWKS / discovery requests. Inline on
#: the validator's request path, so kept tight to bound tail latency.
HTTP_TIMEOUT_SECONDS: float = 5.0


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OAuth2Config:
    """OAuth2 validation + advertisement config.

    Validation fields (`issuer`, `audience`, and one of `jwks_url` /
    `jwks_path`) gate the bearer-JWT middleware. Advertisement fields
    (`token_url`, `authorization_url`, `scopes`) are emitted onto the
    agent card so OAuth2 clients know how to obtain a token.

    Exactly one of `jwks_url` or `jwks_path` must be set:
    - `jwks_url`: production-shape — the validator fetches the JWKS at
      this URL on demand and caches the response.
    - `jwks_path`: static JSON file — useful in tests and air-gapped
      deployments where the operator vendors keys explicitly.

    `scopes` advertises what the operator's IdP exposes; the
    middleware does NOT enforce any scope today (no `aud`-vs-scope
    mapping). Adding scope enforcement is an extension.
    """

    issuer: str
    audience: str
    jwks_url: Optional[str] = None
    jwks_path: Optional[Path] = None
    # Advertisement-only fields. Optional — operators with a
    # client-credentials-only flow won't need an authorization_url, etc.
    token_url: Optional[str] = None
    authorization_url: Optional[str] = None
    scopes: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.jwks_url is None and self.jwks_path is None:
            raise ValueError(
                "OAuth2Config requires one of jwks_url or jwks_path "
                "to validate token signatures."
            )
        if self.jwks_url is not None and self.jwks_path is not None:
            raise ValueError(
                "OAuth2Config jwks_url and jwks_path are mutually "
                "exclusive; pick one."
            )


@dataclass(frozen=True)
class OIDCConfig:
    """OpenID Connect validation + advertisement config.

    `discovery_url` is the full URL of the OIDC discovery document
    (e.g. `https://idp.example.com/.well-known/openid-configuration`)
    — the value the agent card publishes verbatim under
    `securitySchemes.openIdConnect.openIdConnectUrl`. The validator
    fetches this URL once (cached), reads `jwks_uri`, then fetches +
    caches the JWKS.

    `audience` is required — OIDC discovery doesn't provide it.
    Issuer is read from the discovery doc (`iss` validation against
    that value), so operators don't double-specify.
    """

    discovery_url: str
    audience: str


# ---------------------------------------------------------------------------
# JWKS sources
# ---------------------------------------------------------------------------


class JWKSSource:
    """Async-callable producing the current JWKS (`{"keys": [...]}`).

    Concrete subclasses cover the three shapes in `OAuth2Config` /
    `OIDCConfig`. Each `get_jwks()` call returns either a cached
    response (within TTL) or a fresh fetch — callers don't see the
    difference and never need to invalidate explicitly.
    """

    async def get_jwks(self) -> List[Dict[str, Any]]:  # pragma: no cover — abstract
        raise NotImplementedError

    async def get_issuer(self) -> Optional[str]:
        """Issuer the source claims (OIDC discovery doc's `iss`).

        Returns None for sources that don't carry issuer info — the
        validator falls back to the operator-supplied issuer (i.e.
        `OAuth2Config.issuer`)."""
        return None


class StaticJWKSSource(JWKSSource):
    """JWKS loaded from a local JSON file, mtime-cached.

    Tests and air-gapped deployments. The file is the truth — no
    HTTP, no TTL. The previous shape re-read + parsed on every
    request, which is fine at low rates but compounds quickly under
    load (a thousand-RPS operator burns a thousand `read_text` +
    `json.loads` per second on the same kilobyte).

    The mtime cache keeps the rotation property the operator expects
    (drop a new `jwks.json` in place; the next request picks it up,
    no restart needed): `os.stat()` is cheap, and we only re-read +
    re-parse when the mtime has actually moved. The stat itself is
    still synchronous on each call so the operator can rotate
    without `kill -HUP`.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = asyncio.Lock()
        self._cached_mtime_ns: Optional[int] = None
        self._cached_keys: Optional[List[Dict[str, Any]]] = None

    async def get_jwks(self) -> List[Dict[str, Any]]:
        # `stat` runs in-thread because it's cheap (single syscall,
        # no blocking I/O of consequence). If the mtime matches what
        # we have cached, hand back the parsed keys directly —
        # zero file I/O on the hot path.
        mtime_ns = self._path.stat().st_mtime_ns
        if (
            self._cached_keys is not None
            and self._cached_mtime_ns == mtime_ns
        ):
            return self._cached_keys
        async with self._lock:
            # Re-check inside the lock: another coroutine may have
            # refreshed while we were waiting. Without the recheck a
            # burst of concurrent requests after a rotation would
            # each re-read + re-parse.
            mtime_ns = self._path.stat().st_mtime_ns
            if (
                self._cached_keys is not None
                and self._cached_mtime_ns == mtime_ns
            ):
                return self._cached_keys
            text = await asyncio.to_thread(self._path.read_text)
            data = json.loads(text)
            keys = list(data.get("keys", []))
            self._cached_keys = keys
            self._cached_mtime_ns = mtime_ns
            return keys


class HTTPJWKSSource(JWKSSource):
    """JWKS fetched from a URL with TTL caching.

    Production OAuth2 path. The injected `http_client` lets
    `build_app` swap in `_SSRFGuardedTransport` for real-network
    deployments and tests pass an `ASGITransport` mounted on a fake
    JWKS server.

    Refusal-to-fetch (HTTP error, malformed JSON) raises so the
    validator surfaces a 401 with a logged failure — silently using a
    stale cache past TTL would let an attacker keep using a leaked
    key for hours after rotation.
    """

    def __init__(
        self,
        url: str,
        *,
        http_client: httpx.AsyncClient,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._url = url
        self._client = http_client
        self._ttl = cache_ttl_seconds
        self._cached: Optional[List[Dict[str, Any]]] = None
        self._cached_at: float = 0.0
        # Coalesce concurrent refreshes so 100 simultaneous requests
        # after cache expiry don't each fire a JWKS fetch.
        self._lock = asyncio.Lock()

    async def get_jwks(self) -> List[Dict[str, Any]]:
        now = time.monotonic()
        if self._cached is not None and (now - self._cached_at) < self._ttl:
            return self._cached
        async with self._lock:
            # Re-check inside the lock — another coroutine may have
            # refreshed while we were waiting.
            now = time.monotonic()
            if (
                self._cached is not None
                and (now - self._cached_at) < self._ttl
            ):
                return self._cached
            keys = await _fetch_jwks(self._client, self._url)
            self._cached = keys
            self._cached_at = now
            return keys


class OIDCDiscoveryJWKSSource(JWKSSource):
    """JWKS resolved via an OIDC discovery doc with TTL caching.

    Two-stage fetch: the first call resolves the discovery doc to
    pick up `jwks_uri` and `issuer`, then fetches the JWKS itself.
    Both responses are cached with the same TTL — IdPs that rotate
    keys typically also republish the discovery doc, so caching
    them in lockstep keeps the validator self-healing on rotation.

    Stores the discovery doc's `issuer` so callers (the validator)
    can use it for `iss` claim validation rather than requiring the
    operator to duplicate the URL on the CLI.
    """

    def __init__(
        self,
        discovery_url: str,
        *,
        http_client: httpx.AsyncClient,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._discovery_url = discovery_url
        self._client = http_client
        self._ttl = cache_ttl_seconds
        self._cached_keys: Optional[List[Dict[str, Any]]] = None
        self._cached_keys_at: float = 0.0
        self._cached_issuer: Optional[str] = None
        self._cached_jwks_uri: Optional[str] = None
        self._cached_discovery_at: float = 0.0
        self._lock = asyncio.Lock()

    async def get_issuer(self) -> Optional[str]:
        await self._ensure_discovery_fresh()
        return self._cached_issuer

    async def get_jwks(self) -> List[Dict[str, Any]]:
        now = time.monotonic()
        if (
            self._cached_keys is not None
            and (now - self._cached_keys_at) < self._ttl
        ):
            return self._cached_keys
        async with self._lock:
            now = time.monotonic()
            if (
                self._cached_keys is not None
                and (now - self._cached_keys_at) < self._ttl
            ):
                return self._cached_keys
            await self._ensure_discovery_fresh_locked()
            assert self._cached_jwks_uri is not None
            keys = await _fetch_jwks(self._client, self._cached_jwks_uri)
            self._cached_keys = keys
            self._cached_keys_at = now
            return keys

    async def _ensure_discovery_fresh(self) -> None:
        now = time.monotonic()
        if (
            self._cached_jwks_uri is not None
            and (now - self._cached_discovery_at) < self._ttl
        ):
            return
        async with self._lock:
            await self._ensure_discovery_fresh_locked()

    async def _ensure_discovery_fresh_locked(self) -> None:
        now = time.monotonic()
        if (
            self._cached_jwks_uri is not None
            and (now - self._cached_discovery_at) < self._ttl
        ):
            return
        try:
            response = await self._client.get(
                self._discovery_url, timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            doc = response.json()
        except Exception as e:
            raise JWKSFetchError(
                f"oidc discovery fetch failed for {self._discovery_url!r}: {e}"
            ) from e
        jwks_uri = doc.get("jwks_uri")
        issuer = doc.get("issuer")
        if not jwks_uri:
            raise JWKSFetchError(
                f"oidc discovery doc at {self._discovery_url!r} "
                f"missing jwks_uri"
            )
        self._cached_jwks_uri = jwks_uri
        self._cached_issuer = issuer
        self._cached_discovery_at = now


class JWKSFetchError(RuntimeError):
    """Raised by JWKS sources when a fetch fails (HTTP error, malformed
    JSON, missing `jwks_uri` in a discovery doc). The validator catches
    this precisely so the 401 it returns names "could not fetch keys"
    rather than masking the failure as a generic invalid-token rejection.
    """


async def _fetch_jwks(
    client: httpx.AsyncClient, url: str,
) -> List[Dict[str, Any]]:
    """Fetch and parse a JWKS document from `url`.

    Pulled out so both `HTTPJWKSSource` and the discovery path share
    the same error-shape mapping (everything wrong → `JWKSFetchError`).
    """
    try:
        response = await client.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        response.raise_for_status()
        doc = response.json()
    except Exception as e:
        raise JWKSFetchError(
            f"jwks fetch failed for {url!r}: {e}"
        ) from e
    keys = doc.get("keys")
    if not isinstance(keys, list):
        raise JWKSFetchError(
            f"jwks doc at {url!r} missing or malformed `keys` array"
        )
    return list(keys)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class JWTValidator:
    """Validates a single bearer JWT against an issuer + audience and a
    JWKS source.

    Async — the JWKS fetch is async, and the middleware's dispatch is
    too. `validate(token)` returns None on success or a short error
    string on failure (used for log lines, not echoed to the wire so a
    probing attacker can't distinguish "wrong audience" from "expired"
    via response timing or content).

    `issuer` may be None when wired against an OIDC source — in that
    case the source's discovery-doc `issuer` field is the source of
    truth. Resolved on first validate() call so a misconfigured IdP
    surfaces as a clean 401 rather than a startup crash.
    """

    def __init__(
        self,
        *,
        audience: str,
        jwks_source: JWKSSource,
        issuer: Optional[str] = None,
        algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
        clock_skew_seconds: int = DEFAULT_CLOCK_SKEW_SECONDS,
    ) -> None:
        self._issuer = issuer
        self._audience = audience
        self._jwks_source = jwks_source
        self._algorithms = list(algorithms)
        self._clock_skew = clock_skew_seconds

    async def validate(self, token: str) -> Optional[str]:
        """Return None if `token` is a valid JWT under our config,
        else a short error message describing the failure.

        Never raises — the middleware turns any non-None return into
        a 401. Logging the error here would double-log (the middleware
        already logs); returning the string lets the caller decide.
        """
        # Parse the unverified header to find the `kid`. PyJWT raises
        # on a malformed JWT (e.g., not three base64 segments) — catch
        # so we surface a clean error string instead of an opaque
        # exception.
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as e:
            return f"malformed token header: {e}"

        kid = header.get("kid")

        try:
            keys = await self._jwks_source.get_jwks()
        except JWKSFetchError as e:
            logger.warning("JWKS fetch failed during validation: %s", e)
            return "jwks unavailable"

        key = self._select_key(keys, kid)
        if key is None:
            return f"no JWK matches kid={kid!r}"

        # Asymmetric-only JWK whitelist. The algorithm-list at decode
        # time refuses HS256/etc., but `PyJWK` will happily build an
        # HMAC key from a malformed `oct` JWK. Refusing at JWK
        # ingestion gives operators a clean "your JWKS contains a key
        # shape we don't accept" signal AND keeps the symmetric-key
        # class out of the validation flow even if a future
        # maintainer widens `algorithms`.
        kty = key.get("kty")
        if kty not in {"RSA", "EC"}:
            return f"unsupported JWK kty={kty!r} (only RSA/EC accepted)"

        # OIDC sources carry the canonical issuer in the discovery
        # doc; prefer it over our (possibly None) startup-time value
        # so an operator who provides only an OIDC discovery URL
        # doesn't have to also pass `--oauth2-issuer`.
        issuer = self._issuer
        if issuer is None:
            try:
                issuer = await self._jwks_source.get_issuer()
            except JWKSFetchError as e:
                # `get_issuer` may re-fetch the OIDC discovery doc on
                # cache miss and raise on transport failure. Mirror
                # `get_jwks()`'s error path: log + return a clean
                # error string so `validate()` keeps its
                # "Never raises" contract.
                logger.warning("OIDC discovery fetch failed: %s", e)
                return "jwks unavailable"
            if issuer is None:
                return "issuer unconfigured and not in jwks source"

        try:
            jwt.decode(
                token,
                key=PyJWK(key).key,
                algorithms=self._algorithms,
                audience=self._audience,
                issuer=issuer,
                leeway=self._clock_skew,
                # `nbf` verified by PyJWT only when the claim is
                # present; we don't *require* it because some IdPs
                # emit only `iat`. `iss` and `aud` ARE required —
                # without them the validator wouldn't be doing its
                # job (a token missing `iss` would skip issuer-check).
                options={"require": ["exp", "iat", "iss", "aud"]},
            )
        except jwt.ExpiredSignatureError:
            return "token expired"
        except jwt.ImmatureSignatureError:
            return "token not yet valid"
        except jwt.InvalidAudienceError:
            return "wrong audience"
        except jwt.InvalidIssuerError:
            return "wrong issuer"
        except jwt.InvalidSignatureError:
            return "invalid signature"
        except jwt.PyJWTError as e:
            return f"invalid token: {e}"
        return None

    def _select_key(
        self,
        keys: List[Dict[str, Any]],
        kid: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Pick the JWK matching `kid` from `keys`.

        - If `kid` is set, exact match by kid (the common case — most
          IdPs stamp every token's header with the kid that signed it).
        - If `kid` is unset AND there's exactly one key in the JWKS,
          use that key (operator with a single-key IdP).
        - Otherwise None — silently picking the first key would let an
          attacker who knows the IdP's previously-rotated-out (but
          still-listed) key forge tokens that validate.
        """
        if kid is not None:
            for k in keys:
                if k.get("kid") == kid:
                    return k
            return None
        if len(keys) == 1:
            return keys[0]
        return None


# ---------------------------------------------------------------------------
# Factory: config → validator
# ---------------------------------------------------------------------------


def build_validator(
    *,
    oauth2: Optional[OAuth2Config] = None,
    oidc: Optional[OIDCConfig] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Optional[JWTValidator]:
    """Build a JWT validator from operator config.

    Returns None if neither config is set (no JWT auth wired).
    Raises if both are set — the validator only handles one
    issuer at a time; multi-issuer is an explicit follow-up.

    `http_client` is required when `oauth2.jwks_url` is set or when
    `oidc` is set (both need outbound HTTP). Static `oauth2.jwks_path`
    doesn't need it.
    """
    if oauth2 is None and oidc is None:
        return None
    if oauth2 is not None and oidc is not None:
        raise ValueError(
            "Configure exactly one of OAuth2Config / OIDCConfig — "
            "multi-issuer JWT validation is not supported."
        )
    if oauth2 is not None:
        if oauth2.jwks_path is not None:
            source: JWKSSource = StaticJWKSSource(oauth2.jwks_path)
        else:
            assert oauth2.jwks_url is not None  # see __post_init__
            if http_client is None:
                raise ValueError(
                    "OAuth2 with jwks_url requires an httpx client"
                )
            source = HTTPJWKSSource(
                oauth2.jwks_url, http_client=http_client,
            )
        return JWTValidator(
            issuer=oauth2.issuer,
            audience=oauth2.audience,
            jwks_source=source,
        )
    assert oidc is not None
    if http_client is None:
        raise ValueError("OIDCConfig requires an httpx client")
    source = OIDCDiscoveryJWKSSource(
        oidc.discovery_url, http_client=http_client,
    )
    return JWTValidator(
        issuer=None,  # filled from discovery doc on first validate()
        audience=oidc.audience,
        jwks_source=source,
    )
