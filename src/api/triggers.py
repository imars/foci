"""Remote/external inbound triggers (focus_021).

Funnels webhook / email / cron events through a single ingress that
spawns a session + submits a task to the runtime. Keeps a bounded
in-memory ledger of recent triggers for Dash observability. Signature
verification is HMAC-SHA256 using a configurable shared secret; when
no secret is set, the endpoint still functions but logs a WARN.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


MAX_LEDGER = 50  # rolling window of recent triggers
MAX_PAYLOAD_CHARS = 8_000  # per-trigger payload bound


@dataclass
class TriggerRecord:
    id: str
    source: str        # webhook | email | cron | manual
    prompt: str        # the user-equivalent prompt extracted from the payload
    received_at: float
    from_addr: str = ""
    subject: str = ""
    task_id: Optional[str] = None
    session_id: Optional[str] = None
    status: str = "pending"  # pending | spawned | failed | blocked
    error: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TriggerLedger:
    """In-memory bounded ledger of recent triggers + thread-safe append."""

    _instance: Optional["TriggerLedger"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._records: List[TriggerRecord] = []

    @classmethod
    def get(cls) -> "TriggerLedger":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def record(self, rec: TriggerRecord) -> None:
        with self._lock:
            self._records.append(rec)
            if len(self._records) > MAX_LEDGER:
                self._records = self._records[-MAX_LEDGER:]

    def update(self, trigger_id: str, **fields) -> None:
        with self._lock:
            for r in self._records:
                if r.id == trigger_id:
                    for k, v in fields.items():
                        setattr(r, k, v)
                    return

    def recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return [r.as_dict() for r in self._records[-limit:][::-1]]

    def clear_for_tests(self) -> None:
        with self._lock:
            self._records.clear()


def _load_config() -> Dict[str, Any]:
    """Read `triggers:` from config/config.yaml. Returns defaults on any error."""
    defaults = {
        "enabled": True,
        "hmac_secret": "",            # when empty, signature is advisory only
        "rate_limit_per_min": 60,     # per IP
        "email": {"enabled": False, "poll_interval_s": 300},
    }
    try:
        import yaml
        from pathlib import Path
        p = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        if p.exists():
            data = yaml.safe_load(p.read_text()) or {}
            cfg = data.get("triggers") or {}
            merged = dict(defaults)
            merged.update(cfg)
            # email sub-dict: merge shallowly so tests can override one field
            if isinstance(cfg.get("email"), dict):
                merged["email"] = {**defaults["email"], **cfg["email"]}
            return merged
    except Exception:
        pass
    return defaults


def _resolve_hmac_secret(cfg: Dict[str, Any]) -> str:
    """HMAC secret from config > FOCI_TRIGGER_SECRET env var > empty."""
    secret = str(cfg.get("hmac_secret") or "")
    if not secret:
        secret = os.environ.get("FOCI_TRIGGER_SECRET", "") or ""
    return secret


def verify_signature(secret: str, body_bytes: bytes,
                      received_signature: str) -> bool:
    """HMAC-SHA256 verification using constant-time compare.

    Returns True when no secret is configured (caller logged a WARN).
    False only when a secret is set AND signatures don't match.
    """
    if not secret:
        return True  # advisory mode — request accepted without signature
    if not received_signature:
        return False
    digest = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256)
    expected = digest.hexdigest()
    # Support both raw-hex and `sha256=<hex>` prefixed signatures.
    candidate = received_signature
    if candidate.startswith("sha256="):
        candidate = candidate[7:]
    return hmac.compare_digest(expected, candidate)


def extract_prompt(payload: Dict[str, Any]) -> str:
    """Pull a user-equivalent prompt out of a heterogeneous payload.

    Preference order:
      1. explicit 'prompt' key
      2. 'text' / 'content' / 'message' / 'body' keys
      3. fallback: serialise the payload bounded to MAX_PAYLOAD_CHARS
    """
    if not isinstance(payload, dict):
        return str(payload)[:MAX_PAYLOAD_CHARS]
    for k in ("prompt", "text", "content", "message", "body"):
        v = payload.get(k)
        if isinstance(v, str) and v.strip():
            return v[:MAX_PAYLOAD_CHARS]
    # Dict fallback — compact repr
    import json
    try:
        return json.dumps(payload, default=str)[:MAX_PAYLOAD_CHARS]
    except Exception:
        return str(payload)[:MAX_PAYLOAD_CHARS]


async def spawn_from_trigger(
    runtime,
    source: str,
    prompt: str,
    from_addr: str = "",
    subject: str = "",
    session_id: Optional[str] = None,
) -> TriggerRecord:
    """Record a trigger and fire runtime.run_task() for the extracted prompt.

    The caller's signature-verification / rate-limit gates must pass
    BEFORE this is invoked. At proactivity 0 (silent) the trigger is
    recorded with status 'blocked' and no task is spawned, per the
    focus_018 chat-first baseline.

    `session_id` is optional — when provided, the trigger spawns into
    the caller's pre-created session (Heimdall channel adapters use
    this to stash channel metadata on the session before the pipeline
    can emit task_complete, closing a race window). When omitted, a
    fresh session is created as before.
    """
    from src.memory.session_store import get_session_store
    ledger = TriggerLedger.get()
    rec = TriggerRecord(
        id=uuid.uuid4().hex[:8],
        source=source,
        prompt=prompt[:MAX_PAYLOAD_CHARS],
        received_at=time.time(),
        from_addr=from_addr[:200] if from_addr else "",
        subject=subject[:200] if subject else "",
    )
    ledger.record(rec)

    proactivity = int(getattr(runtime, "_proactivity", 1))
    if proactivity <= 0:
        ledger.update(rec.id, status="blocked",
                       error="silent mode — trigger recorded but not dispatched")
        return rec

    try:
        store = get_session_store()
        if session_id:
            sid = session_id
        else:
            sess = store.create(title=f"{source}: {subject or prompt[:40]}")
            sid = sess["id"]
        task_id = await runtime.run_task(prompt, session_id=sid)
        ledger.update(rec.id, status="spawned",
                       task_id=task_id, session_id=sid)
    except Exception as exc:
        ledger.update(rec.id, status="failed", error=str(exc)[:400])
    # Re-read the record with the final fields.
    with TriggerLedger._lock:
        for r in ledger._records:
            if r.id == rec.id:
                return r
    return rec


def reset_for_tests() -> None:
    TriggerLedger.get().clear_for_tests()


# ======================================================================
# Email poller (focus_021 inc.2)
# ======================================================================

async def _email_poll_once(runtime) -> int:
    """Single IMAP fetch pass. Returns the number of new triggers fired.

    Never raises — any IMAP / network failure is logged and the poller
    continues on the next tick. A silent no-op when IMAP creds are
    missing.
    """
    try:
        from src.skills.email_skill import get_email_skill
        skill = get_email_skill()
    except Exception as exc:
        print(f"⚠️ [triggers.email] skill unavailable: {exc}")
        return 0
    if not getattr(skill, "_imap_host", "") or not getattr(skill, "_imap_user", ""):
        return 0
    try:
        import asyncio
        msgs = await asyncio.to_thread(
            skill.fetch_inbox, 10, True  # limit=10, unread_only=True
        )
    except Exception as exc:
        print(f"⚠️ [triggers.email] fetch_inbox failed: {exc}")
        return 0
    fired = 0
    for m in msgs or []:
        uid = str(m.get("uid") or "")
        subject = str(m.get("subject") or "")
        body = str(m.get("body") or m.get("text") or "")[:MAX_PAYLOAD_CHARS]
        from_addr = str(m.get("from") or "")
        if not body and not subject:
            continue
        prompt = f"Subject: {subject}\n\n{body}" if subject else body
        try:
            await spawn_from_trigger(
                runtime, source="email", prompt=prompt,
                from_addr=from_addr, subject=subject,
            )
            fired += 1
            # Mark read to prevent re-firing on the next poll
            if uid:
                try:
                    skill.mark_read(uid)
                except Exception:
                    pass
        except Exception as exc:
            print(f"⚠️ [triggers.email] spawn_from_trigger failed: {exc}")
    return fired


async def run_email_poller(runtime, poll_interval_s: int = 300) -> None:
    """Long-running poller task. Linear backoff on repeated failures."""
    import asyncio
    backoff = 1.0
    while True:
        try:
            await _email_poll_once(runtime)
            backoff = 1.0  # reset on success
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ [triggers.email] poller iteration failed: {exc}")
            backoff = min(backoff * 2, 60.0)
        await asyncio.sleep(max(poll_interval_s, 1) * backoff)


async def start_email_poller_if_configured(runtime) -> bool:
    """If triggers.email.enabled + IMAP creds are set, start the poller.

    Returns True when the poller was started, False when skipped. Never
    raises — failure to start is a silent no-op so server boot is never
    blocked by trigger misconfig.
    """
    try:
        cfg = _load_config()
        if not cfg.get("enabled", True):
            return False
        email_cfg = cfg.get("email") or {}
        if not email_cfg.get("enabled", False):
            return False
        try:
            from src.skills.email_skill import get_email_skill
            skill = get_email_skill()
        except Exception:
            return False
        if not getattr(skill, "_imap_host", "") or not getattr(skill, "_imap_user", ""):
            return False
        import asyncio
        interval = int(email_cfg.get("poll_interval_s") or 300)
        asyncio.create_task(run_email_poller(runtime, interval))
        print(f"📬 [triggers.email] poller started (interval {interval}s)")
        return True
    except Exception as exc:
        print(f"⚠️ [triggers.email] failed to start poller: {exc}")
        return False
