# tests/test_email_skill.py
"""Unit tests for EmailSkill — message parsing, search query translation,
attachment building. Uses mocked IMAP/SMTP (no real server needed)."""
import os
import sys
import tempfile
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from email.utils import formataddr, formatdate, make_msgid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parents[1]))

from src.skills.email_skill import EmailSkill, get_email_skill, _format_imap_date


# ── Fixtures ─────────────────────────────────────────────────────────

def _make_simple_email(from_="alice@example.com", to="loki@foqi.org",
                       subject="Test Subject", body="Hello, world!",
                       message_id="<test-001@example.com>") -> bytes:
    """Create a simple plain-text email as raw bytes."""
    msg = MIMEText(body, "plain", "utf-8")
    msg["From"] = from_
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = message_id
    return msg.as_bytes()


def _make_multipart_email(body_text="Plain body", body_html="<p>HTML body</p>",
                          attachment_name="report.pdf",
                          attachment_data=b"fake-pdf-content") -> bytes:
    """Create a multipart email with text, HTML, and an attachment."""
    msg = MIMEMultipart("mixed")
    msg["From"] = "bob@example.com"
    msg["To"] = "loki@foqi.org"
    msg["Subject"] = "Multipart Test"
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = "<test-002@example.com>"
    msg["In-Reply-To"] = "<test-001@example.com>"
    msg["References"] = "<test-000@example.com> <test-001@example.com>"

    # Text + HTML alternative
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(body_text, "plain", "utf-8"))
    alt.attach(MIMEText(body_html, "html", "utf-8"))
    msg.attach(alt)

    # Attachment
    att = MIMEBase("application", "octet-stream")
    att.set_payload(attachment_data)
    encoders.encode_base64(att)
    att.add_header("Content-Disposition", f'attachment; filename="{attachment_name}"')
    msg.attach(att)

    return msg.as_bytes()


def _make_encoded_header_email() -> bytes:
    """Create an email with RFC 2047 encoded subject and from."""
    msg = MIMEText("Encoded header test", "plain", "utf-8")
    msg["From"] = "=?utf-8?b?SsO8cmdlbg==?= <juergen@example.com>"
    msg["To"] = "loki@foqi.org"
    msg["Subject"] = "=?utf-8?q?Re=3A_M=C3=B6bius_strip?="
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = "<test-003@example.com>"
    return msg.as_bytes()


@pytest.fixture
def skill():
    """Create an EmailSkill without connecting to any server."""
    with patch.dict(os.environ, {
        "EMAIL_IMAP_HOST": "imap.test.com",
        "EMAIL_IMAP_PORT": "993",
        "EMAIL_SMTP_HOST": "smtp.test.com",
        "EMAIL_SMTP_PORT": "465",
        "EMAIL_USER": "loki@foqi.org",
        "EMAIL_PASSWORD": "test-password",
        "EMAIL_FROM_NAME": "Loki",
        "EMAIL_FROM_ADDRESS": "loki@foqi.org",
    }):
        s = EmailSkill()
        yield s


# ── Message parsing tests ────────────────────────────────────────────

class TestParseMessage:
    def test_simple_plain_text(self, skill):
        raw = _make_simple_email()
        parsed = skill._parse_message(raw, uid="42")

        assert parsed["uid"] == "42"
        assert parsed["from"] == "alice@example.com"
        assert parsed["to"] == "loki@foqi.org"
        assert parsed["subject"] == "Test Subject"
        assert parsed["message_id"] == "<test-001@example.com>"
        assert "Hello, world!" in parsed["body_text"]
        assert parsed["body_html"] == ""
        assert parsed["attachments"] == []

    def test_multipart_with_attachment(self, skill):
        raw = _make_multipart_email()
        parsed = skill._parse_message(raw, uid="99")

        assert parsed["subject"] == "Multipart Test"
        assert "Plain body" in parsed["body_text"]
        assert "<p>HTML body</p>" in parsed["body_html"]
        assert len(parsed["attachments"]) == 1
        assert parsed["attachments"][0]["filename"] == "report.pdf"
        assert parsed["attachments"][0]["size"] > 0
        assert parsed["in_reply_to"] == "<test-001@example.com>"
        assert "<test-000@example.com>" in parsed["references"]

    def test_encoded_headers(self, skill):
        raw = _make_encoded_header_email()
        parsed = skill._parse_message(raw, uid="7")

        assert "Jürgen" in parsed["from"]
        assert "Möbius" in parsed["subject"]


# ── Search query parser tests ────────────────────────────────────────

class TestSearchQueryParser:
    def test_from_filter(self):
        assert EmailSkill._parse_search_query("from:alice") == 'FROM "alice"'

    def test_subject_filter(self):
        assert EmailSkill._parse_search_query("subject:meeting") == 'SUBJECT "meeting"'

    def test_combined_filters(self):
        result = EmailSkill._parse_search_query("from:alice subject:meeting")
        assert 'FROM "alice"' in result
        assert 'SUBJECT "meeting"' in result

    def test_date_filter(self):
        result = EmailSkill._parse_search_query("since:2024-01-15")
        assert 'SINCE "15-Jan-2024"' in result

    def test_before_filter(self):
        result = EmailSkill._parse_search_query("before:2024-06-01")
        assert 'BEFORE "01-Jun-2024"' in result

    def test_free_text(self):
        result = EmailSkill._parse_search_query("invoice")
        assert 'TEXT "invoice"' in result

    def test_mixed_filters_and_text(self):
        result = EmailSkill._parse_search_query("from:bob urgent invoice")
        assert 'FROM "bob"' in result
        assert 'TEXT "urgent"' in result
        assert 'TEXT "invoice"' in result

    def test_empty_query(self):
        assert EmailSkill._parse_search_query("") == "ALL"

    def test_url_not_treated_as_filter(self):
        result = EmailSkill._parse_search_query("https://example.com")
        assert 'TEXT "https://example.com"' in result


# ── IMAP date formatting ────────────────────────────────────────────

class TestImapDateFormat:
    def test_standard_date(self):
        assert _format_imap_date("2024-01-15") == "15-Jan-2024"

    def test_already_formatted(self):
        assert _format_imap_date("15-Jan-2024") == "15-Jan-2024"

    def test_invalid_date_passthrough(self):
        assert _format_imap_date("not-a-date") == "not-a-date"


# ── Attachment building ──────────────────────────────────────────────

class TestBuildAttachment:
    def test_build_from_file(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("attachment content")

        part = EmailSkill._build_attachment(str(test_file))
        assert part.get_filename() == "test.txt"
        assert part.get_content_type() == "application/octet-stream"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            EmailSkill._build_attachment("/nonexistent/file.txt")


# ── Send (mocked SMTP) ──────────────────────────────────────────────

class TestSend:
    def test_send_simple(self, skill):
        mock_smtp = MagicMock()
        skill._smtp = mock_smtp
        skill._smtp_host = "smtp.test.com"

        result = skill.send(to="ian@foqi.org", subject="Hello", body="Test body")

        assert result["ok"] is True
        assert result["message_id"]
        mock_smtp.sendmail.assert_called_once()
        args = mock_smtp.sendmail.call_args
        assert args[0][0] == "loki@foqi.org"  # from
        assert "ian@foqi.org" in args[0][1]    # to list

    def test_send_with_cc_bcc(self, skill):
        mock_smtp = MagicMock()
        skill._smtp = mock_smtp
        skill._smtp_host = "smtp.test.com"

        result = skill.send(
            to="ian@foqi.org",
            subject="With CC",
            body="Body",
            cc="alice@example.com",
            bcc="bob@example.com",
        )

        assert result["ok"] is True
        recipients = mock_smtp.sendmail.call_args[0][1]
        assert "ian@foqi.org" in recipients
        assert "alice@example.com" in recipients
        assert "bob@example.com" in recipients

    def test_send_with_reply_to(self, skill):
        mock_smtp = MagicMock()
        skill._smtp = mock_smtp
        skill._smtp_host = "smtp.test.com"

        result = skill.send(
            to="alice@example.com",
            subject="Re: Original",
            body="Reply body",
            reply_to_msg_id="<original-123@example.com>",
        )

        assert result["ok"] is True
        # Verify the raw message contains In-Reply-To header
        raw_msg = mock_smtp.sendmail.call_args[0][2]
        assert "In-Reply-To: <original-123@example.com>" in raw_msg
        assert "References: <original-123@example.com>" in raw_msg


# ── UID extraction (from runtime_wrapper) ────────────────────────────

class TestUidExtraction:
    def test_uid_with_keyword(self):
        from src.api.runtime_wrapper import _extract_uid
        assert _extract_uid("read message uid 42") == "42"
        assert _extract_uid("read message #123") == "123"
        assert _extract_uid("open msg 7") == "7"

    def test_uid_standalone_number(self):
        from src.api.runtime_wrapper import _extract_uid
        assert _extract_uid("reply to 55 saying thanks") == "55"

    def test_no_uid(self):
        from src.api.runtime_wrapper import _extract_uid
        assert _extract_uid("check my email") is None


# ── Singleton ────────────────────────────────────────────────────────

class TestSingleton:
    def test_get_email_skill_returns_same_instance(self):
        import src.skills.email_skill as mod
        mod._email_skill_instance = None  # Reset
        with patch.dict(os.environ, {"EMAIL_IMAP_HOST": "test", "EMAIL_USER": "x", "EMAIL_PASSWORD": "y"}):
            a = get_email_skill()
            b = get_email_skill()
            assert a is b
        mod._email_skill_instance = None  # Clean up
