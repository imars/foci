# src/skills/email_skill.py
"""EmailSkill — IMAP/SMTP email management for Foci agents.

Provider-agnostic: works with any IMAP4_SSL + SMTP_SSL mailbox
(Zoho, Migadu, Fastmail, Gmail, etc.). Zero external dependencies —
uses only Python stdlib (imaplib, smtplib, email).

Config via environment variables:
  EMAIL_IMAP_HOST, EMAIL_IMAP_PORT (default 993)
  EMAIL_SMTP_HOST, EMAIL_SMTP_PORT (default 465)
  EMAIL_USER, EMAIL_PASSWORD
  EMAIL_FROM_NAME, EMAIL_FROM_ADDRESS
"""
import imaplib
import smtplib
import os
import re
import time
from datetime import datetime
from email import policy
from email.header import decode_header as _decode_header
from email.message import EmailMessage
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate, make_msgid, parseaddr, parsedate_to_datetime
from email import encoders, message_from_bytes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _decode_header_value(raw: str) -> str:
    """Decode RFC 2047 encoded header into a plain string."""
    if not raw:
        return ""
    parts = _decode_header(raw)
    decoded = []
    for data, charset in parts:
        if isinstance(data, bytes):
            decoded.append(data.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(data)
    return " ".join(decoded)


def _safe_date(msg) -> Optional[datetime]:
    """Extract a datetime from a message's Date header, or None."""
    raw = msg.get("Date", "")
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw)
    except Exception:
        return None


class EmailSkill:
    """Singleton email skill — IMAP/SMTP via stdlib only."""

    def __init__(self):
        # IMAP (reading) — e.g. Gmail for Cloudflare Email Routing forwarding
        self._imap_host = os.environ.get("EMAIL_IMAP_HOST", "")
        self._imap_port = int(os.environ.get("EMAIL_IMAP_PORT", "993"))
        self._imap_user = os.environ.get("EMAIL_IMAP_USER", "") or os.environ.get("EMAIL_USER", "")
        self._imap_password = os.environ.get("EMAIL_IMAP_PASSWORD", "") or os.environ.get("EMAIL_PASSWORD", "")

        # SMTP (sending) — e.g. Resend SMTP
        self._smtp_host = os.environ.get("EMAIL_SMTP_HOST", "")
        self._smtp_port = int(os.environ.get("EMAIL_SMTP_PORT", "465"))
        self._smtp_user = os.environ.get("EMAIL_SMTP_USER", "") or os.environ.get("EMAIL_USER", "")
        self._smtp_password = os.environ.get("EMAIL_SMTP_PASSWORD", "") or os.environ.get("EMAIL_PASSWORD", "")

        # Identity
        self._from_name = os.environ.get("EMAIL_FROM_NAME", "Loki")
        self._from_addr = os.environ.get("EMAIL_FROM_ADDRESS", self._imap_user)

        self._imap: Optional[imaplib.IMAP4_SSL] = None
        self._smtp: Optional[smtplib.SMTP_SSL] = None

        imap_ok = bool(self._imap_host and self._imap_user and self._imap_password)
        smtp_ok = bool(self._smtp_host and self._smtp_user and self._smtp_password)
        parts = []
        if imap_ok:
            parts.append(f"IMAP={self._imap_host}")
        if smtp_ok:
            parts.append(f"SMTP={self._smtp_host}")
        status = ", ".join(parts) if parts else "NOT CONFIGURED (set EMAIL_* env vars)"
        print(f"📧 [EmailSkill] Initialized — {status}")

    # ── Connection management ────────────────────────────────────────

    def _ensure_imap(self) -> imaplib.IMAP4_SSL:
        """Return a live IMAP connection, reconnecting if needed."""
        if self._imap is not None:
            try:
                self._imap.noop()
                return self._imap
            except Exception:
                self._imap = None

        if not self._imap_host:
            raise RuntimeError("EMAIL_IMAP_HOST not configured")

        conn = imaplib.IMAP4_SSL(self._imap_host, self._imap_port)
        conn.login(self._imap_user, self._imap_password)
        self._imap = conn
        print(f"📧 [EmailSkill] IMAP connected to {self._imap_host}")
        return conn

    def _ensure_smtp(self) -> smtplib.SMTP_SSL:
        """Return a live SMTP connection, reconnecting if needed."""
        if self._smtp is not None:
            try:
                self._smtp.noop()
                return self._smtp
            except Exception:
                self._smtp = None

        if not self._smtp_host:
            raise RuntimeError("EMAIL_SMTP_HOST not configured")

        conn = smtplib.SMTP_SSL(self._smtp_host, self._smtp_port)
        conn.login(self._smtp_user, self._smtp_password)
        self._smtp = conn
        print(f"📧 [EmailSkill] SMTP connected to {self._smtp_host}")
        return conn

    def _imap_op(self, fn, *args, **kwargs):
        """Execute an IMAP operation with one automatic reconnect on failure."""
        try:
            return fn(self._ensure_imap(), *args, **kwargs)
        except (imaplib.IMAP4.abort, imaplib.IMAP4.error, OSError):
            self._imap = None
            return fn(self._ensure_imap(), *args, **kwargs)

    # ── Sending ──────────────────────────────────────────────────────

    def send(self, to: str | List[str], subject: str, body: str,
             cc: str | List[str] | None = None,
             bcc: str | List[str] | None = None,
             reply_to_msg_id: str | None = None,
             attachments: List[str] | None = None,
             html: bool = False) -> Dict[str, Any]:
        """Send an email. Returns {"ok": True, "message_id": "..."}."""
        # focus_015 inc.2: destructive_remote — gated through the matrix.
        try:
            from src.skills.permissions import enforce, current_proactivity
            enforce("email_skill", "send",
                    proactivity=current_proactivity())
        except Exception as exc:
            if type(exc).__name__ == "PermissionDenied":
                return {"ok": False, "error": str(exc)}
            raise
        if isinstance(to, str):
            to = [to]
        if isinstance(cc, str):
            cc = [cc]
        if isinstance(bcc, str):
            bcc = [bcc]

        # Build message
        if attachments:
            msg = MIMEMultipart("mixed")
            content_type = "html" if html else "plain"
            msg.attach(MIMEText(body, content_type, "utf-8"))
            for path in attachments:
                msg.attach(self._build_attachment(path))
        else:
            content_type = "html" if html else "plain"
            msg = MIMEText(body, content_type, "utf-8")

        msg_id = make_msgid(domain=self._from_addr.split("@")[-1] if "@" in self._from_addr else "foqi.org")
        msg["Message-ID"] = msg_id
        msg["From"] = formataddr((self._from_name, self._from_addr))
        msg["To"] = ", ".join(to)
        if cc:
            msg["Cc"] = ", ".join(cc)
        msg["Subject"] = subject
        msg["Date"] = formatdate(localtime=True)

        if reply_to_msg_id:
            msg["In-Reply-To"] = reply_to_msg_id
            msg["References"] = reply_to_msg_id

        # All recipients
        all_recipients = list(to)
        if cc:
            all_recipients.extend(cc)
        if bcc:
            all_recipients.extend(bcc)

        smtp = self._ensure_smtp()
        try:
            smtp.sendmail(self._from_addr, all_recipients, msg.as_string())
        except (smtplib.SMTPException, OSError):
            # Reconnect once and retry
            self._smtp = None
            smtp = self._ensure_smtp()
            smtp.sendmail(self._from_addr, all_recipients, msg.as_string())

        print(f"📧 [EmailSkill] Sent to {to} — {subject[:60]}")
        return {"ok": True, "message_id": msg_id}

    @staticmethod
    def _build_attachment(file_path: str) -> MIMEBase:
        """Create a MIME attachment from a local file."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Attachment not found: {file_path}")
        part = MIMEBase("application", "octet-stream")
        part.set_payload(p.read_bytes())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f'attachment; filename="{p.name}"')
        return part

    # ── Fetching ─────────────────────────────────────────────────────

    def fetch_inbox(self, limit: int = 20, unread_only: bool = False) -> List[Dict[str, Any]]:
        """Fetch recent messages from INBOX."""
        return self.fetch_folder("INBOX", limit=limit, unread_only=unread_only)

    def fetch_folder(self, folder: str = "INBOX", limit: int = 20,
                     unread_only: bool = False) -> List[Dict[str, Any]]:
        """Fetch message summaries from an IMAP folder."""
        def _fetch(conn):
            conn.select(folder, readonly=True)
            criteria = "UNSEEN" if unread_only else "ALL"
            _typ, data = conn.search(None, criteria)
            uids = data[0].split()
            if not uids:
                return []
            # Take the most recent `limit` messages
            recent_uids = uids[-limit:]
            results = []
            # Fetch in one batch for efficiency
            uid_range = b",".join(recent_uids)
            _typ, msg_data = conn.fetch(uid_range, "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE MESSAGE-ID)])")
            for i in range(0, len(msg_data), 2):
                if msg_data[i] is None:
                    continue
                raw_meta = msg_data[i]
                if not isinstance(raw_meta, tuple) or len(raw_meta) < 2:
                    continue
                header_bytes = raw_meta[1]
                flags_str = raw_meta[0].decode("utf-8", errors="replace") if isinstance(raw_meta[0], bytes) else str(raw_meta[0])

                parsed = message_from_bytes(header_bytes)
                uid_match = re.search(rb"(\d+)", raw_meta[0]) if isinstance(raw_meta[0], bytes) else None
                uid_str = uid_match.group(1).decode() if uid_match else str(i // 2)

                results.append({
                    "uid": uid_str,
                    "from": _decode_header_value(parsed.get("From", "")),
                    "to": _decode_header_value(parsed.get("To", "")),
                    "subject": _decode_header_value(parsed.get("Subject", "")),
                    "date": parsed.get("Date", ""),
                    "message_id": parsed.get("Message-ID", ""),
                    "unread": "\\Seen" not in flags_str,
                })
            # Return newest first
            results.reverse()
            return results

        return self._imap_op(_fetch)

    def fetch_message(self, uid: str, folder: str = "INBOX") -> Dict[str, Any]:
        """Fetch a full message by UID."""
        def _fetch(conn):
            conn.select(folder, readonly=True)
            _typ, data = conn.fetch(uid.encode(), "(RFC822)")
            if not data or data[0] is None:
                return {"error": f"Message {uid} not found"}
            raw = data[0][1] if isinstance(data[0], tuple) else data[0]
            return self._parse_message(raw, uid)

        return self._imap_op(_fetch)

    def _parse_message(self, raw_bytes: bytes, uid: str = "") -> Dict[str, Any]:
        """Parse raw email bytes into a structured dict."""
        msg = message_from_bytes(raw_bytes, policy=policy.default)
        body_text = ""
        body_html = ""
        attachments = []

        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
                cd = str(part.get("Content-Disposition", ""))
                if "attachment" in cd:
                    attachments.append({
                        "filename": part.get_filename() or "unnamed",
                        "content_type": ct,
                        "size": len(part.get_payload(decode=True) or b""),
                    })
                elif ct == "text/plain" and not body_text:
                    payload = part.get_payload(decode=True)
                    if payload:
                        body_text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
                elif ct == "text/html" and not body_html:
                    payload = part.get_payload(decode=True)
                    if payload:
                        body_html = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                text = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
                if msg.get_content_type() == "text/html":
                    body_html = text
                else:
                    body_text = text

        return {
            "uid": uid,
            "message_id": msg.get("Message-ID", ""),
            "from": _decode_header_value(msg.get("From", "")),
            "to": _decode_header_value(msg.get("To", "")),
            "cc": _decode_header_value(msg.get("Cc", "")),
            "subject": _decode_header_value(msg.get("Subject", "")),
            "date": msg.get("Date", ""),
            "body_text": body_text,
            "body_html": body_html,
            "attachments": attachments,
            "in_reply_to": msg.get("In-Reply-To", ""),
            "references": msg.get("References", ""),
        }

    # ── Search ───────────────────────────────────────────────────────

    def search(self, query: str, folder: str = "INBOX", limit: int = 20) -> List[Dict[str, Any]]:
        """Search emails. Supports from:X subject:Y since:YYYY-MM-DD or free text."""
        criteria = self._parse_search_query(query)

        def _search(conn):
            conn.select(folder, readonly=True)
            _typ, data = conn.search(None, criteria)
            uids = data[0].split()
            if not uids:
                return []
            recent_uids = uids[-limit:]
            results = []
            for uid_bytes in reversed(recent_uids):
                _typ, msg_data = conn.fetch(uid_bytes, "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE MESSAGE-ID)])")
                if not msg_data or msg_data[0] is None:
                    continue
                raw = msg_data[0]
                if not isinstance(raw, tuple) or len(raw) < 2:
                    continue
                parsed = message_from_bytes(raw[1])
                flags_str = raw[0].decode("utf-8", errors="replace") if isinstance(raw[0], bytes) else str(raw[0])
                results.append({
                    "uid": uid_bytes.decode(),
                    "from": _decode_header_value(parsed.get("From", "")),
                    "to": _decode_header_value(parsed.get("To", "")),
                    "subject": _decode_header_value(parsed.get("Subject", "")),
                    "date": parsed.get("Date", ""),
                    "message_id": parsed.get("Message-ID", ""),
                    "unread": "\\Seen" not in flags_str,
                })
            return results

        return self._imap_op(_search)

    @staticmethod
    def _parse_search_query(query: str) -> str:
        """Translate a human-friendly query into IMAP SEARCH criteria.

        Supports:
            from:alice          → FROM "alice"
            to:bob              → TO "bob"
            subject:meeting     → SUBJECT "meeting"
            since:2024-01-15    → SINCE "15-Jan-2024"
            before:2024-06-01   → BEFORE "01-Jun-2024"
            bare words          → TEXT "word"
        """
        parts = []
        tokens = query.split()
        for token in tokens:
            if ":" in token and not token.startswith("http"):
                key, val = token.split(":", 1)
                key_lower = key.lower()
                if key_lower == "from":
                    parts.append(f'FROM "{val}"')
                elif key_lower == "to":
                    parts.append(f'TO "{val}"')
                elif key_lower == "subject":
                    parts.append(f'SUBJECT "{val}"')
                elif key_lower in ("since", "after"):
                    parts.append(f'SINCE "{_format_imap_date(val)}"')
                elif key_lower in ("before", "until"):
                    parts.append(f'BEFORE "{_format_imap_date(val)}"')
                else:
                    parts.append(f'TEXT "{token}"')
            else:
                parts.append(f'TEXT "{token}"')

        if not parts:
            return "ALL"
        if len(parts) == 1:
            return parts[0]
        # IMAP AND is implicit when criteria are space-separated
        return " ".join(parts)

    # ── Threading ────────────────────────────────────────────────────

    def fetch_thread(self, message_id: str, folder: str = "INBOX") -> List[Dict[str, Any]]:
        """Fetch all messages in a thread by following References/In-Reply-To."""
        def _thread(conn):
            conn.select(folder, readonly=True)
            # Find messages that reference this message_id
            # Also find the original message itself
            thread_ids = {message_id}
            messages = []

            # Search for messages referencing this ID (limited scan)
            _typ, data = conn.search(None, f'HEADER "References" "{message_id}"')
            ref_uids = data[0].split() if data[0] else []

            _typ, data = conn.search(None, f'HEADER "In-Reply-To" "{message_id}"')
            reply_uids = data[0].split() if data[0] else []

            _typ, data = conn.search(None, f'HEADER "Message-ID" "{message_id}"')
            self_uids = data[0].split() if data[0] else []

            all_uids = set(self_uids + ref_uids + reply_uids)

            for uid_bytes in all_uids:
                _typ, msg_data = conn.fetch(uid_bytes, "(RFC822)")
                if msg_data and msg_data[0] and isinstance(msg_data[0], tuple):
                    parsed = self._parse_message(msg_data[0][1], uid_bytes.decode())
                    messages.append(parsed)
                    # Expand thread: look at references from fetched messages
                    refs = parsed.get("references", "")
                    if refs:
                        for ref_id in refs.split():
                            ref_id = ref_id.strip("<>")
                            if ref_id and f"<{ref_id}>" not in thread_ids:
                                thread_ids.add(f"<{ref_id}>")

            # Sort by date
            messages.sort(key=lambda m: m.get("date", ""))
            return messages

        return self._imap_op(_thread)

    # ── Attachments ──────────────────────────────────────────────────

    def download_attachment(self, uid: str, attachment_index: int = 0,
                           save_dir: str | None = None,
                           folder: str = "INBOX") -> str:
        """Download an attachment to disk. Returns the saved file path."""
        def _download(conn):
            conn.select(folder, readonly=True)
            _typ, data = conn.fetch(uid.encode(), "(RFC822)")
            if not data or data[0] is None:
                raise ValueError(f"Message {uid} not found")
            raw = data[0][1] if isinstance(data[0], tuple) else data[0]
            msg = message_from_bytes(raw, policy=policy.default)

            idx = 0
            for part in msg.walk():
                cd = str(part.get("Content-Disposition", ""))
                if "attachment" not in cd:
                    continue
                if idx == attachment_index:
                    filename = part.get_filename() or f"attachment_{idx}"
                    payload = part.get_payload(decode=True)
                    if not payload:
                        raise ValueError(f"Empty attachment at index {attachment_index}")
                    dest = Path(save_dir) if save_dir else Path("out") / "attachments"
                    dest.mkdir(parents=True, exist_ok=True)
                    filepath = dest / filename
                    filepath.write_bytes(payload)
                    print(f"📧 [EmailSkill] Downloaded attachment: {filepath}")
                    return str(filepath)
                idx += 1
            raise IndexError(f"No attachment at index {attachment_index} in message {uid}")

        return self._imap_op(_download)

    # ── Folder management ────────────────────────────────────────────

    def list_folders(self) -> List[str]:
        """List IMAP folders."""
        def _list(conn):
            _typ, data = conn.list()
            folders = []
            for item in data:
                if isinstance(item, bytes):
                    # Format: (\\flags) "delimiter" "name"
                    match = re.search(rb'"([^"]+)"$', item)
                    if match:
                        folders.append(match.group(1).decode("utf-8", errors="replace"))
                    else:
                        # Try last space-separated token
                        parts = item.decode("utf-8", errors="replace").split()
                        if parts:
                            folders.append(parts[-1].strip('"'))
            return folders

        return self._imap_op(_list)

    def move_message(self, uid: str, dest_folder: str, folder: str = "INBOX") -> bool:
        """Move a message to another folder."""
        def _move(conn):
            conn.select(folder)
            # Copy then delete original
            _typ, _data = conn.copy(uid.encode(), dest_folder)
            conn.store(uid.encode(), "+FLAGS", "\\Deleted")
            conn.expunge()
            print(f"📧 [EmailSkill] Moved {uid} → {dest_folder}")
            return True

        return self._imap_op(_move)

    def mark_read(self, uid: str, folder: str = "INBOX") -> bool:
        """Mark a message as read."""
        def _mark(conn):
            conn.select(folder)
            conn.store(uid.encode(), "+FLAGS", "\\Seen")
            return True
        return self._imap_op(_mark)

    def mark_unread(self, uid: str, folder: str = "INBOX") -> bool:
        """Mark a message as unread."""
        def _mark(conn):
            conn.select(folder)
            conn.store(uid.encode(), "-FLAGS", "\\Seen")
            return True
        return self._imap_op(_mark)

    # ── Convenience ──────────────────────────────────────────────────

    def reply(self, uid: str, body: str, folder: str = "INBOX",
              attachments: List[str] | None = None) -> Dict[str, Any]:
        """Reply to a message by UID. Auto-sets subject, recipients, and threading headers."""
        original = self.fetch_message(uid, folder=folder)
        if "error" in original:
            return original

        # Determine reply-to address
        reply_to = original.get("from", "")
        subject = original.get("subject", "")
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"

        return self.send(
            to=reply_to,
            subject=subject,
            body=body,
            reply_to_msg_id=original.get("message_id", ""),
            attachments=attachments,
        )

    def close(self):
        """Close connections gracefully."""
        if self._imap:
            try:
                self._imap.logout()
            except Exception:
                pass
            self._imap = None
        if self._smtp:
            try:
                self._smtp.quit()
            except Exception:
                pass
            self._smtp = None


# ── Helpers ──────────────────────────────────────────────────────────

def _format_imap_date(date_str: str) -> str:
    """Convert YYYY-MM-DD to DD-Mon-YYYY for IMAP SEARCH."""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return dt.strftime("%d-%b-%Y")
    except ValueError:
        return date_str  # Pass through if already formatted


# ── Singleton ────────────────────────────────────────────────────────

_email_skill_instance: Optional[EmailSkill] = None


def get_email_skill() -> EmailSkill:
    """Singleton accessor."""
    global _email_skill_instance
    if _email_skill_instance is None:
        _email_skill_instance = EmailSkill()
    return _email_skill_instance
