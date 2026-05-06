"""HMAC-signed push-notification dispatch for the A2A server.

The A2A spec recommends signing webhook payloads (RSA/ECDSA-signed JWT
with a JWKS endpoint, plus a short replay window via timestamp). The
SDK's stock `BasePushNotificationSender` does NOT sign — it only
echoes a per-config opaque `token` back as `X-A2A-Notification-Token`,
which is a basic shared-secret check.

This module ships the *minimal* spec-aligned step up: HMAC-SHA256 over
the request body using the per-config `token` as the shared secret.
Receivers verify by recomputing the HMAC; replay attacks are bounded
by a `<5min` timestamp window. ECDSA-JWT + JWKS is a follow-up.

Wire shape on each POST:

    POST <client-registered URL>
    Content-Type: application/json
    X-A2A-Notification-Timestamp: <unix-seconds>
    X-A2A-Notification-Signature: sha256=<hex HMAC>

    {<MessageToDict(StreamResponse(event))>}

Signed string: `f"{timestamp}.{body}"` (Stripe-style — bind the
timestamp into the MAC so an attacker can't replay an old payload
under a fresh timestamp).

If the per-config `token` is empty, we skip signing entirely and fall
back to the SDK's default behavior. That keeps the door open for
clients that don't want signing without forcing them through this
sender (the `BasePushNotificationSender` is still a valid choice;
operators pick at server startup).

SSRF defense: webhook URLs are fully client-supplied. We layer two
defenses, mirroring the pattern `src/agents/a2a_backend.py` uses for
outbound A2A peer calls:

1. Inline `_ssrf_check_a2a_url` at dispatch time. Catches the obvious
   refusals (cloud-metadata IPs, RFC1918, loopback) before any
   connect attempt, and turns the rejection into a clean delivery
   failure (logged + return False) rather than a transport-level
   exception.
2. `_SSRFGuardedTransport` wrapping the production httpx client (via
   `build_app`). Re-validates on every request and pins the validated
   IP literal into the URL so the actual TCP connect uses the IP we
   approved, not whatever DNS happens to return at connect time
   (closing the DNS-rebind TOCTOU window).

`allow_local=True` (constructor arg, surfaced via the
`--allow-local-push-webhooks` Click flag) relaxes the IP-range gate
for local development against `localhost:port` webhooks. Default off.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any, Optional

from google.protobuf.json_format import MessageToDict

from a2a.server.tasks import BasePushNotificationSender
from a2a.server.tasks.push_notification_config_store import (
    PushNotificationConfigStore,
)
from a2a.server.tasks.push_notification_sender import PushNotificationEvent
from a2a.types.a2a_pb2 import TaskPushNotificationConfig
from a2a.utils.proto_utils import to_stream_response

from src.runtime._ssrf import _ssrf_check_a2a_url


logger = logging.getLogger(__name__)


class PushNotificationSSRFError(RuntimeError):
    """Raised by `_SSRFGuardedTransport` when an outbound webhook POST
    is refused by the SSRF guard. Wrapped here so `_dispatch_notification`
    can catch it precisely (rather than a generic `Exception`) and log
    a targeted failure message instead of an opaque transport error.
    """


#: Header carrying the unix-epoch seconds at which the notification was
#: signed. Receivers reject payloads with a timestamp outside their
#: tolerated window (spec recommends `<5min`).
TIMESTAMP_HEADER = "X-A2A-Notification-Timestamp"

#: Header carrying `sha256=<hex>` HMAC of `f"{timestamp}.{body}"` using
#: the per-config token as the shared secret. Format mirrors GitHub
#: webhook's `X-Hub-Signature-256` for receiver code that's already been
#: written against that convention.
SIGNATURE_HEADER = "X-A2A-Notification-Signature"


def compute_signature(secret: str, timestamp: str, body: bytes) -> str:
    """Return `sha256=<hex>` HMAC of `f"{timestamp}.{body}"`.

    Pulled out as a module-level function so receivers in our test
    suite (and any operator writing a webhook) can import the same
    primitive used to produce the header — no risk of the verifier and
    signer drifting apart.
    """
    mac = hmac.new(
        key=secret.encode("utf-8"),
        msg=timestamp.encode("ascii") + b"." + body,
        digestmod=hashlib.sha256,
    )
    return f"sha256={mac.hexdigest()}"


class SignedPushNotificationSender(BasePushNotificationSender):
    """`BasePushNotificationSender` + HMAC signing of the request body
    + inline SSRF refusal of cloud-metadata / RFC1918 / loopback URLs.

    Same constructor shape as the parent, plus `allow_local` to relax
    the SSRF check for local development (mirrors
    `developer_spawn(allow_local=…)` and `A2ABackend.allow_local`).
    Default `allow_local=False`: any RFC1918, loopback, link-local,
    multicast, or cloud-metadata URL is refused.

    Defense layering: this in-line check turns SSRF refusal into a
    clean `_dispatch_notification` False (logged at WARNING). The
    matching `_SSRFGuardedTransport` wrap on the production httpx
    client (in `build_app`) re-validates per-request and pins the
    validated IP, closing the DNS-rebind TOCTOU window between the
    in-line check and the connect. Both layers run in production;
    only the in-line check runs under tests with an injected
    `httpx.ASGITransport` (which has no real DNS to defend against).
    """

    def __init__(
        self,
        httpx_client: Any,
        config_store: PushNotificationConfigStore,
        *,
        allow_local: bool = False,
    ) -> None:
        super().__init__(
            httpx_client=httpx_client, config_store=config_store,
        )
        self._allow_local = allow_local

    async def _dispatch_notification(
        self,
        event: PushNotificationEvent,
        push_info: TaskPushNotificationConfig,
        task_id: str,
    ) -> bool:
        url = push_info.url
        # SSRF check upfront so the rejection log line names the URL
        # explicitly and the failure surfaces through the same
        # `return False` path as transport errors. Without this the
        # `_SSRFGuardedTransport` wrap would still refuse the request,
        # but the rejection would surface as a generic transport
        # exception and the caller would have no easy way to
        # distinguish "webhook is misconfigured" from "webhook is down".
        ssrf_err = _ssrf_check_a2a_url(url, allow_local=self._allow_local)
        if ssrf_err is not None:
            logger.warning(
                "Push-notification refused for task_id=%s: %s",
                task_id, ssrf_err,
            )
            return False

        # Serialize once. We need both the bytes (to compute the MAC)
        # and the same bytes on the wire — handing `json=` to httpx
        # would re-serialize and risk a different byte representation
        # (key ordering, whitespace) than what we signed. `sort_keys`
        # locks the serialization to be byte-stable across SDK versions
        # that may introduce non-deterministic dict ordering, so a
        # receiver that re-serializes (rather than hashing raw incoming
        # bytes) can still reproduce the signed payload.
        body = MessageToDict(to_stream_response(event))
        body_bytes = json.dumps(
            body, separators=(",", ":"), sort_keys=True,
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if push_info.token:
            timestamp = str(int(time.time()))
            headers[TIMESTAMP_HEADER] = timestamp
            headers[SIGNATURE_HEADER] = compute_signature(
                push_info.token, timestamp, body_bytes,
            )
        else:
            logger.info(
                "Push-notification config for task_id=%s has no token; "
                "dispatching unsigned. Receivers cannot verify "
                "authenticity. Register with a non-empty token to opt "
                "into HMAC signing.",
                task_id,
            )

        try:
            response = await self._client.post(
                url, content=body_bytes, headers=headers,
            )
            response.raise_for_status()
            logger.info(
                "Push-notification sent for task_id=%s to URL: %s",
                task_id, url,
            )
        except PushNotificationSSRFError as e:
            # Re-validation by `_SSRFGuardedTransport` (DNS-rebind
            # defense) caught a host that resolved to a private IP
            # between our in-line check and the connect. Log at WARN
            # — operator needs to know the registered URL is
            # adversarial — and surface as a clean delivery failure.
            logger.warning(
                "Push-notification refused at transport for "
                "task_id=%s: %s", task_id, e,
            )
            return False
        except Exception:
            logger.exception(
                "Error sending push-notification for task_id=%s to "
                "URL: %s.", task_id, url,
            )
            return False
        return True
