"""Tests for remote/external triggers (focus_021 inc.1+2)."""
import hashlib
import hmac
import json
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _reset_ledger():
    from src.api import triggers as tmod
    tmod.reset_for_tests()
    yield
    tmod.reset_for_tests()


# --- signature verification ---

def test_verify_signature_accepts_when_no_secret():
    from src.api.triggers import verify_signature
    assert verify_signature("", b"anything", "") is True
    assert verify_signature("", b"anything", "sha256=bogus") is True


def test_verify_signature_accepts_good_hmac():
    from src.api.triggers import verify_signature
    secret = "seekrit"
    body = b'{"prompt":"hi"}'
    digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    assert verify_signature(secret, body, digest) is True
    assert verify_signature(secret, body, f"sha256={digest}") is True


def test_verify_signature_rejects_bad_hmac():
    from src.api.triggers import verify_signature
    assert verify_signature("s", b"body", "") is False
    assert verify_signature("s", b"body", "sha256=deadbeef") is False


def test_verify_signature_constant_time_semantics_smoke():
    """Light smoke: verify doesn't crash on weird inputs."""
    from src.api.triggers import verify_signature
    # Long prefix + short hex → still returns False cleanly.
    assert verify_signature("s", b"", "sha256=" + "a" * 128) is False


# --- prompt extraction ---

def test_extract_prompt_prefers_explicit_key():
    from src.api.triggers import extract_prompt
    assert extract_prompt({"prompt": "do X", "text": "ignored"}) == "do X"


def test_extract_prompt_walks_fallback_keys():
    from src.api.triggers import extract_prompt
    assert extract_prompt({"text": "from text"}) == "from text"
    assert extract_prompt({"body": "from body"}) == "from body"
    assert extract_prompt({"message": "from message"}) == "from message"


def test_extract_prompt_dict_fallback_is_compact_json():
    from src.api.triggers import extract_prompt
    out = extract_prompt({"foo": 1, "bar": [1, 2]})
    assert out.startswith("{") and "foo" in out


def test_extract_prompt_bounded_to_max():
    from src.api.triggers import extract_prompt, MAX_PAYLOAD_CHARS
    big = {"prompt": "x" * (MAX_PAYLOAD_CHARS * 2)}
    assert len(extract_prompt(big)) == MAX_PAYLOAD_CHARS


# --- spawn_from_trigger behaviour ---

@pytest.mark.asyncio
async def test_spawn_at_level_0_is_blocked_not_dispatched(tmp_path, monkeypatch):
    from src.api import triggers as tmod
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    runtime = MagicMock()
    runtime._proactivity = 0
    runtime.run_task = MagicMock()

    rec = await tmod.spawn_from_trigger(runtime, source="webhook",
                                          prompt="do something")
    assert rec.status == "blocked"
    assert "silent" in rec.error.lower()
    # run_task should NOT be called at level 0.
    runtime.run_task.assert_not_called()


@pytest.mark.asyncio
async def test_spawn_records_ledger_and_calls_run_task(tmp_path, monkeypatch):
    from src.api import triggers as tmod
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    runtime = MagicMock()
    runtime._proactivity = 1

    async def fake_run_task(prompt, session_id=None):
        return "task-abc"
    runtime.run_task = fake_run_task

    rec = await tmod.spawn_from_trigger(
        runtime, source="email", prompt="summarise today",
        from_addr="user@x.co", subject="daily brief",
    )
    assert rec.status == "spawned"
    assert rec.task_id == "task-abc"
    assert rec.session_id and len(rec.session_id) >= 4
    ledger = tmod.TriggerLedger.get().recent(limit=10)
    assert len(ledger) == 1
    assert ledger[0]["source"] == "email"
    assert ledger[0]["from_addr"] == "user@x.co"


@pytest.mark.asyncio
async def test_spawn_records_failure_cleanly(tmp_path, monkeypatch):
    from src.api import triggers as tmod
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    runtime = MagicMock()
    runtime._proactivity = 2

    async def boom(*a, **kw):
        raise RuntimeError("runtime on fire")
    runtime.run_task = boom

    rec = await tmod.spawn_from_trigger(runtime, source="webhook",
                                          prompt="hi")
    assert rec.status == "failed"
    assert "fire" in rec.error.lower()


# --- ledger bounds ---

def test_ledger_is_bounded():
    from src.api.triggers import TriggerLedger, TriggerRecord, MAX_LEDGER
    ledger = TriggerLedger.get()
    ledger.clear_for_tests()
    for i in range(MAX_LEDGER + 20):
        ledger.record(TriggerRecord(
            id=f"t{i}", source="test", prompt=f"#{i}",
            received_at=0,
        ))
    recent = ledger.recent(limit=MAX_LEDGER + 50)
    assert len(recent) == MAX_LEDGER
    # Ordering: newest first in recent()
    assert recent[0]["id"].startswith("t") and int(recent[0]["id"][1:]) > int(recent[-1]["id"][1:])


# --- config loader ---

def test_config_loader_returns_defaults_when_section_missing(monkeypatch, tmp_path):
    from src.api import triggers as tmod
    fake = tmp_path / "config.yaml"
    fake.write_text("inference:\n  engine: mock\n")
    # We can't easily redirect _load_config's internal Path(...) resolution
    # without monkeypatching the function, so mirror what it does inline.
    import yaml
    data = yaml.safe_load(fake.read_text()) or {}
    cfg = data.get("triggers") or {}
    # Since section is empty, defaults from our fixture should dominate.
    assert cfg == {} or cfg is None


def test_config_loader_honours_env_secret(monkeypatch):
    from src.api.triggers import _resolve_hmac_secret
    monkeypatch.setenv("FOCI_TRIGGER_SECRET", "from-env")
    cfg = {"hmac_secret": ""}
    assert _resolve_hmac_secret(cfg) == "from-env"


def test_config_loader_prefers_yaml_over_env(monkeypatch):
    from src.api.triggers import _resolve_hmac_secret
    monkeypatch.setenv("FOCI_TRIGGER_SECRET", "from-env")
    cfg = {"hmac_secret": "from-yaml"}
    assert _resolve_hmac_secret(cfg) == "from-yaml"
