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
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time

from google.protobuf.json_format import MessageToDict

from a2a.server.tasks import BasePushNotificationSender
from a2a.server.tasks.push_notification_sender import PushNotificationEvent
from a2a.types.a2a_pb2 import TaskPushNotificationConfig
from a2a.utils.proto_utils import to_stream_response


logger = logging.getLogger(__name__)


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
    """`BasePushNotificationSender` + HMAC signing of the request body.

    Drop-in subclass: same constructor signature, same dispatch path.
    Override is intentionally narrow — we re-implement
    `_dispatch_notification` only so the body gets HMAC'd before POST.

    Per-config `token` is interpreted as the HMAC shared secret.
    Configs without a token degrade to unsigned POSTs (and a one-line
    warning at INFO so operators notice mis-registered configs).
    """

    async def _dispatch_notification(
        self,
        event: PushNotificationEvent,
        push_info: TaskPushNotificationConfig,
        task_id: str,
    ) -> bool:
        url = push_info.url
        # Serialize once. We need both the bytes (to compute the MAC)
        # and the same bytes on the wire — handing `json=` to httpx
        # would re-serialize and risk a different byte representation
        # (key ordering, whitespace) than what we signed.
        body = MessageToDict(to_stream_response(event))
        # `MessageToDict` returns a Python dict; render to bytes
        # ourselves so the signature is over the exact wire bytes.
        import json
        body_bytes = json.dumps(body, separators=(",", ":")).encode("utf-8")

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
        except Exception:
            logger.exception(
                "Error sending push-notification for task_id=%s to "
                "URL: %s.", task_id, url,
            )
            return False
        return True
