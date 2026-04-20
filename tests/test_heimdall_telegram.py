"""Heimdall M0 — Telegram adapter + webhook tests.

Covers (heimdall.md §6 M0 success criteria):
  - Adapter parses Telegram payloads into ChannelEvent correctly.
  - Adapter's send() builds the right outbound request + returns a
    typed SendResult, including capability mismatches.
  - Webhook verifies the secret-token header and rejects bad secrets.
  - Webhook enforces the allowlist — blocked senders record a
    `blocked` TriggerLedger entry and do NOT spawn tasks.
  - End-to-end: a valid allowlisted webhook POST spawns a task.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.channels.telegram.adapter import TelegramAdapter
from src.channels.telegram.webhook import SECRET_HEADER, build_router
from src.channels.types import Capability, CapabilityUnavailable, ChannelEvent


# --- adapter: inbound parsing ----------------------------------------

@pytest.mark.asyncio
async def test_adapter_parses_plain_text_message():
    adapter = TelegramAdapter(bot_token="test-token")
    payload = {
        "update_id": 100,
        "message": {
            "message_id": 42,
            "date": 1_700_000_000,
            "chat": {"id": 777, "type": "private"},
            "from": {"id": 12345, "username": "ian", "first_name": "Ian"},
            "text": "summarise today",
        },
    }
    event = await adapter.handle_inbound(payload)
    assert isinstance(event, ChannelEvent)
    assert event.channel == "telegram"
    assert event.sender_id == "12345"
    assert event.sender_name == "ian"
    assert event.text == "summarise today"
    assert event.thread_id == "777"
    assert event.channel_msg_id == "42"


@pytest.mark.asyncio
async def test_adapter_ignores_non_message_updates():
    adapter = TelegramAdapter(bot_token="t")
    # Edited-message updates, callback queries, reactions — all skip.
    assert await adapter.handle_inbound({"edited_message": {}}) is None
    assert await adapter.handle_inbound({"callback_query": {}}) is None
    # Missing text (sticker, photo) — M0 ignores.
    assert await adapter.handle_inbound({
        "message": {"chat": {"id": 1}, "from": {"id": 1}}
    }) is None
    # Non-string text.
    assert await adapter.handle_inbound({
        "message": {"chat": {"id": 1}, "from": {"id": 1}, "text": ""}
    }) is None
    # Not a dict at all.
    assert await adapter.handle_inbound("bogus") is None  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_adapter_falls_back_to_first_last_name_when_no_username():
    adapter = TelegramAdapter(bot_token="t")
    event = await adapter.handle_inbound({
        "message": {
            "message_id": 1,
            "chat": {"id": 1},
            "from": {"id": 9, "first_name": "Ian", "last_name": "Marshall"},
            "text": "hi",
        }
    })
    assert event is not None
    assert event.sender_name == "Ian Marshall"


# --- adapter: outbound send ------------------------------------------

class _FakeResponse:
    def __init__(self, status_code: int = 200, payload=None):
        self.status_code = status_code
        self._payload = payload or {"ok": True, "result": {"message_id": 1001}}

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, response: _FakeResponse):
        self._response = response
        self.calls = []

    async def post(self, url, json=None):
        self.calls.append({"url": url, "json": json})
        return self._response

    async def aclose(self):
        pass


@pytest.mark.asyncio
async def test_send_success_returns_message_id():
    adapter = TelegramAdapter(bot_token="tok")
    fake = _FakeClient(_FakeResponse(200,
        {"ok": True, "result": {"message_id": 501}}))
    result = await adapter.send(
        target="777", content="hello",
        reply_to_message_id="42", client=fake,
    )
    assert result.ok is True
    assert result.channel == "telegram"
    assert result.message_id == "501"
    assert fake.calls[0]["url"].endswith("/bottok/sendMessage")
    assert fake.calls[0]["json"] == {
        "chat_id": "777", "text": "hello", "reply_to_message_id": "42",
    }


@pytest.mark.asyncio
async def test_send_returns_error_on_api_failure():
    adapter = TelegramAdapter(bot_token="tok")
    fake = _FakeClient(_FakeResponse(400,
        {"ok": False, "description": "chat not found"}))
    result = await adapter.send(target="x", content="hi", client=fake)
    assert result.ok is False
    assert "chat not found" in result.error


@pytest.mark.asyncio
async def test_send_without_token_returns_error_not_raise():
    adapter = TelegramAdapter(bot_token="")
    result = await adapter.send(target="x", content="hi")
    assert result.ok is False
    assert "TELEGRAM_BOT_TOKEN" in result.error


@pytest.mark.asyncio
async def test_send_raises_on_unsupported_capability():
    adapter = TelegramAdapter(bot_token="tok")
    with pytest.raises(CapabilityUnavailable):
        await adapter.send(
            target="x", content="hi",
            capabilities={Capability.ATTACHMENT},
        )


# --- webhook: secret token + allowlist -------------------------------

@pytest.fixture
def mock_runtime(monkeypatch, tmp_path):
    """A runtime + session store wired up enough that spawn_from_trigger
    can create a session and call run_task. Uses tmp_path for slate
    isolation to keep tests hermetic."""
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir",
                        lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    runtime = MagicMock()
    runtime._proactivity = 1

    async def fake_run_task(prompt, session_id=None):
        return "task-xyz"
    runtime.run_task = fake_run_task
    return runtime


def _build_app(runtime, channels_config):
    """Build an isolated FastAPI app with only the Telegram router."""
    app = FastAPI()
    app.include_router(build_router(lambda: runtime))

    # Patch the registry + config so the adapter loads and the channel
    # is "enabled" without touching the on-disk config.yaml.
    from src.channels.telegram import adapter as tg_adapter_mod
    tg_adapter_mod._reset_for_tests()

    from src.channels import registry as reg_mod
    reg_mod.load_channels_config = lambda: {"telegram": channels_config}
    reg_mod.get_channel_registry()._reset_for_tests()
    return app


@pytest.fixture(autouse=True)
def _reset_ledger():
    from src.api import triggers as tmod
    tmod.reset_for_tests()
    yield
    tmod.reset_for_tests()


def test_webhook_404_when_channel_disabled(mock_runtime):
    app = _build_app(mock_runtime, {"enabled": False})
    client = TestClient(app)
    r = client.post("/api/channels/telegram/webhook", json={})
    assert r.status_code == 404


def test_webhook_rejects_bad_secret(mock_runtime):
    app = _build_app(mock_runtime, {
        "enabled": True,
        "bot_token": "tok",
        "webhook_secret": "correct-horse-battery-staple",
        "allowed_senders": ["1"],
    })
    client = TestClient(app)
    r = client.post(
        "/api/channels/telegram/webhook",
        json={},
        headers={SECRET_HEADER: "wrong-secret"},
    )
    assert r.status_code == 401


def test_webhook_400_on_non_json_body(mock_runtime):
    app = _build_app(mock_runtime, {
        "enabled": True, "bot_token": "tok",
        "webhook_secret": "", "allowed_senders": ["1"],
    })
    client = TestClient(app)
    # Deliberately not-JSON body
    r = client.post("/api/channels/telegram/webhook",
                    content=b"not json", headers={"content-type": "text/plain"})
    assert r.status_code == 400


def test_webhook_ignores_non_message_update_with_200(mock_runtime):
    app = _build_app(mock_runtime, {
        "enabled": True, "bot_token": "tok",
        "webhook_secret": "", "allowed_senders": ["1"],
    })
    client = TestClient(app)
    r = client.post("/api/channels/telegram/webhook",
                    json={"edited_message": {}})
    assert r.status_code == 200
    assert r.json() == {"status": "ignored"}


def test_webhook_blocks_unallowlisted_sender_and_does_not_spawn(mock_runtime):
    app = _build_app(mock_runtime, {
        "enabled": True,
        "bot_token": "tok",
        "webhook_secret": "",
        "allowed_senders": ["12345"],
    })
    client = TestClient(app)
    payload = {
        "update_id": 1,
        "message": {
            "message_id": 10,
            "chat": {"id": 999, "type": "private"},
            "from": {"id": 88888, "username": "mallory"},
            "text": "/start",
        },
    }
    r = client.post("/api/channels/telegram/webhook", json=payload)
    assert r.status_code == 200
    assert r.json() == {"status": "blocked"}

    # No task spawn, but a ledger entry with status=blocked.
    from src.api.triggers import TriggerLedger
    entries = TriggerLedger.get().recent(limit=10)
    assert len(entries) == 1
    assert entries[0]["status"] == "blocked"
    assert entries[0]["source"] == "channel:telegram"
    assert "telegram:88888" in entries[0]["from_addr"]


def test_webhook_allowlisted_sender_spawns_task(mock_runtime):
    """End-to-end: a valid allowlisted POST spawns via spawn_from_trigger."""
    app = _build_app(mock_runtime, {
        "enabled": True,
        "bot_token": "tok",
        "webhook_secret": "s3cret",
        "allowed_senders": [12345],  # int in config is fine
    })
    client = TestClient(app)
    payload = {
        "update_id": 2,
        "message": {
            "message_id": 77,
            "chat": {"id": 777, "type": "private"},
            "from": {"id": 12345, "username": "ian"},
            "text": "summarise today",
        },
    }
    r = client.post(
        "/api/channels/telegram/webhook",
        json=payload,
        headers={SECRET_HEADER: "s3cret"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "spawned"
    assert body["task_id"] == "task-xyz"
    assert body["session_id"]

    from src.api.triggers import TriggerLedger
    entries = TriggerLedger.get().recent(limit=10)
    assert len(entries) == 1
    assert entries[0]["source"] == "channel:telegram"
    assert entries[0]["status"] == "spawned"


def test_webhook_respects_proactivity_zero(mock_runtime):
    """At proactivity 0 (silent) the webhook should record a blocked
    entry via spawn_from_trigger, not spawn a task. Verifies the
    existing silent-mode semantics still apply to channel triggers."""
    mock_runtime._proactivity = 0
    app = _build_app(mock_runtime, {
        "enabled": True, "bot_token": "tok",
        "webhook_secret": "", "allowed_senders": ["12345"],
    })
    client = TestClient(app)
    payload = {
        "update_id": 3,
        "message": {
            "message_id": 1,
            "chat": {"id": 1},
            "from": {"id": 12345, "username": "ian"},
            "text": "hi",
        },
    }
    r = client.post("/api/channels/telegram/webhook", json=payload)
    assert r.status_code == 200
    from src.api.triggers import TriggerLedger
    entries = TriggerLedger.get().recent(limit=10)
    assert len(entries) == 1
    assert entries[0]["status"] == "blocked"
    assert "silent" in entries[0]["error"].lower()


# --- ChannelEvent / SendResult basic shape ---------------------------

def test_channel_event_to_dict_roundtrips_basics():
    e = ChannelEvent(
        channel="telegram", sender_id="1", sender_name="i",
        text="hi", thread_id="t",
    )
    d = e.to_dict()
    assert d["channel"] == "telegram"
    assert d["text"] == "hi"
    assert d["thread_id"] == "t"


def test_send_result_error_shape():
    from src.channels.types import SendResult
    r = SendResult(ok=False, channel="telegram", error="boom")
    assert r.to_dict() == {
        "ok": False, "channel": "telegram", "message_id": "", "error": "boom",
    }


# --- registry smoke --------------------------------------------------

def test_registry_describes_telegram_when_enabled():
    from src.channels import registry as reg_mod
    reg_mod.load_channels_config = lambda: {"telegram": {"enabled": True}}
    reg_mod.get_channel_registry()._reset_for_tests()
    desc = reg_mod.get_channel_registry().describe()
    names = [d["name"] for d in desc]
    assert "telegram" in names
    entry = next(d for d in desc if d["name"] == "telegram")
    assert entry["enabled"] is True


def test_registry_returns_none_when_channel_disabled():
    from src.channels import registry as reg_mod
    reg_mod.load_channels_config = lambda: {"telegram": {"enabled": False}}
    reg_mod.get_channel_registry()._reset_for_tests()
    assert reg_mod.get_channel_registry().get_adapter("telegram") is None


# --- TelegramSkill (planner-facing) ----------------------------------

@pytest.mark.asyncio
async def test_roundtrip_inbound_then_outbound_uses_same_thread(mock_runtime):
    """Integration: the thread_id carried by the inbound ChannelEvent
    is the chat_id the outbound TelegramSkill posts back to — i.e.
    "Loki replies in the same Telegram thread" (M0 success criterion
    #1 in the spec).

    Flow: webhook POST → spawn_from_trigger → session metadata stashed →
    planner reads metadata → TelegramSkill.send_async → adapter POSTs to
    the same chat_id. No real HTTP in play; adapter is handed a
    fake async client.
    """
    CHAT_ID = 4242
    MSG_ID = 99

    app = _build_app(mock_runtime, {
        "enabled": True,
        "bot_token": "test-token",
        "webhook_secret": "",
        "allowed_senders": [12345],
    })
    client = TestClient(app)

    inbound = {
        "update_id": 7,
        "message": {
            "message_id": MSG_ID,
            "chat": {"id": CHAT_ID, "type": "private"},
            "from": {"id": 12345, "username": "ian"},
            "text": "ping",
        },
    }
    r = client.post("/api/channels/telegram/webhook", json=inbound)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "spawned"
    session_id = body["session_id"]
    assert session_id

    # The webhook stashes channel metadata on the session so the planner
    # has a handle for where to reply. Our fallback writer uses
    # set_setting(f"session:{sid}:channel", meta) — see webhook.py.
    from src.memory.session_store import get_session_store
    meta = get_session_store().get_setting(f"session:{session_id}:channel")
    assert meta is not None, "webhook did not stash channel metadata"
    assert meta["channel"] == "telegram"
    assert str(meta["thread_id"]) == str(CHAT_ID)
    assert str(meta["reply_to_message_id"]) == str(MSG_ID)

    # Now simulate the outbound path: the planner reads session metadata
    # and sends via TelegramSkill → adapter.send() → Bot API POST.
    from src.channels.telegram import adapter as adapter_mod
    from src.channels.types import SendResult

    captured = {}

    async def fake_adapter_send(target, content, capabilities=None, **kw):
        captured["target"] = target
        captured["content"] = content
        captured["reply_to_message_id"] = kw.get("reply_to_message_id")
        return SendResult(ok=True, channel="telegram", message_id="1001")

    # Patch the shared adapter singleton so the skill uses our stub.
    stub = adapter_mod.get_telegram_adapter()
    real_send = stub.send
    stub.send = fake_adapter_send  # type: ignore[assignment]
    try:
        from src.skills.telegram_skill import get_telegram_skill
        skill = get_telegram_skill()
        result = await skill.send_async(
            chat_id=str(meta["thread_id"]),
            text="pong",
            reply_to_message_id=str(meta["reply_to_message_id"]),
        )
    finally:
        stub.send = real_send  # type: ignore[assignment]

    assert result["ok"] is True
    assert result["message_id"] == "1001"
    # The outbound POST goes to the same chat_id that sent the inbound —
    # this is the "reply in the same thread" guarantee.
    assert captured["target"] == str(CHAT_ID)
    assert captured["reply_to_message_id"] == str(MSG_ID)
    assert captured["content"] == "pong"


def test_auto_reply_to_channel_fires_on_task_complete(tmp_path, monkeypatch):
    """Integration: a task_complete event on a channel-originated
    session triggers adapter.send() back to the stashed thread_id.

    This closes the M0 loop — without this, the pipeline produces a
    reply and nothing delivers it back to Telegram. The hook lives in
    EventEmittingRuntime._emit_to_ctx; we drive it by directly
    invoking _maybe_reply_to_channel with a stub adapter, then also
    end-to-end through _emit_to_ctx to confirm the wiring.
    """
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    # Stub the channel registry so we don't rely on real config.
    from src.channels import registry as reg_mod
    from src.channels.types import SendResult

    captured = {}

    class _StubAdapter:
        name = "telegram"

        async def send(self, target, content, capabilities=None, **kw):
            captured["target"] = target
            captured["content"] = content
            captured["reply_to_message_id"] = kw.get("reply_to_message_id")
            return SendResult(ok=True, channel="telegram", message_id="42")

    stub = _StubAdapter()
    monkeypatch.setattr(
        reg_mod, "get_channel_registry",
        lambda: type("R", (), {"get_adapter": staticmethod(lambda n: stub)})(),
    )

    # Create a session and stash channel metadata the way the webhook does.
    store = ss_mod.get_session_store()
    sess = store.create(title="telegram inbound")
    sid = sess["id"]
    store.set_setting(f"session:{sid}:channel", {
        "channel": "telegram",
        "thread_id": "4242",
        "reply_to_message_id": "99",
        "sender_name": "ian",
    })

    # Direct-call the hook (deterministic; avoids pipeline setup).
    from src.api.runtime_wrapper import EventEmittingRuntime

    runtime = EventEmittingRuntime.__new__(EventEmittingRuntime)
    runtime._maybe_reply_to_channel(sid, "pong reply", {"success": True})

    # The hook may dispatch on a worker thread; wait briefly.
    import time
    for _ in range(20):
        if "target" in captured:
            break
        time.sleep(0.05)

    assert captured.get("target") == "4242"
    assert captured.get("content") == "pong reply"
    assert captured.get("reply_to_message_id") == "99"


def test_auto_reply_fires_through_emit_to_ctx_end_to_end(tmp_path, monkeypatch):
    """Regression guard for the content-from-metadata bug caught during
    the M0 live smoke.

    The earlier `test_auto_reply_to_channel_fires_on_task_complete`
    direct-calls `_maybe_reply_to_channel` — which hides bugs in *how*
    `_emit_to_ctx` invokes it. The live smoke found exactly that class
    of bug: the hook read content from `metadata.get("content")` while
    `_emit_to_ctx`'s signature keeps `content` as a separate positional
    arg, so the hook always saw empty content and returned early.

    This test drives the real `_emit_to_ctx("task_complete", ...,
    content="...")` path and asserts the outbound adapter saw the
    reply body. If someone later refactors `_emit_to_ctx`'s signature
    or the hook invocation, this catches the regression.
    """
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    from src.channels import registry as reg_mod
    from src.channels.types import SendResult

    captured = {}

    class _StubAdapter:
        name = "telegram"

        async def send(self, target, content, capabilities=None, **kw):
            captured["target"] = target
            captured["content"] = content
            return SendResult(ok=True, channel="telegram", message_id="e2e")

    stub = _StubAdapter()
    monkeypatch.setattr(
        reg_mod, "get_channel_registry",
        lambda: type("R", (), {"get_adapter": staticmethod(lambda n: stub)})(),
    )

    # Session with channel metadata the way a Telegram webhook would set it.
    store = ss_mod.get_session_store()
    sid = store.create(title="e2e")["id"]
    store.set_setting(f"session:{sid}:channel", {
        "channel": "telegram",
        "thread_id": "4242",
        "reply_to_message_id": "99",
        "sender_name": "ian",
    })

    # Build the minimal TaskContext + runtime shape _emit_to_ctx wants.
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext

    runtime = EventEmittingRuntime.__new__(EventEmittingRuntime)
    ctx = TaskContext.__new__(TaskContext)
    ctx.task_id = "t-e2e"
    ctx.session_id = sid
    ctx.bus = None
    ctx.event_log = []

    # This is the exact call shape the pipeline uses at line ~4082.
    runtime._emit_to_ctx(
        ctx, "task_complete", agent="system",
        content="hello from the pipeline", success=True, task_id=ctx.task_id,
    )

    # The hook schedules on a background thread; wait briefly.
    import time
    for _ in range(40):
        if "content" in captured:
            break
        time.sleep(0.05)

    assert captured.get("target") == "4242"
    assert captured.get("content") == "hello from the pipeline", (
        "if this regresses, the bug is likely in how _emit_to_ctx "
        "forwards (content, metadata) to _maybe_reply_to_channel"
    )


def test_auto_reply_noop_for_non_channel_session(tmp_path, monkeypatch):
    """Sessions without channel metadata (normal web-UI tasks) must
    not trigger adapter lookups or sends. Guards the hook's cost on
    the hot path."""
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None

    from src.channels import registry as reg_mod
    called = {"n": 0}

    def _boom(*a, **kw):
        called["n"] += 1
        raise AssertionError("should not consult registry for non-channel session")

    monkeypatch.setattr(reg_mod, "get_channel_registry", _boom)

    store = ss_mod.get_session_store()
    sess = store.create(title="web ui task")
    sid = sess["id"]

    from src.api.runtime_wrapper import EventEmittingRuntime
    runtime = EventEmittingRuntime.__new__(EventEmittingRuntime)
    runtime._maybe_reply_to_channel(sid, "done", {"success": True})

    assert called["n"] == 0


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_telegram_getme_smoke():
    """Opt-in smoke: if TELEGRAM_BOT_TOKEN is set, hit api.telegram.org's
    /getMe to confirm the token + outbound HTTP path work end-to-end
    against the real service. Runs only when FOCI_LIVE_TESTS=1 (see
    tests/conftest.py). Kept minimal — no message send, no bot pollution.
    """
    import os

    import httpx

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        pytest.skip("TELEGRAM_BOT_TOKEN not set")

    async with httpx.AsyncClient(timeout=10.0) as http:
        resp = await http.get(f"https://api.telegram.org/bot{token}/getMe")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data.get("ok") is True
    assert "username" in (data.get("result") or {}), data


@pytest.mark.asyncio
async def test_telegram_skill_send_delegates_to_adapter():
    from src.channels.telegram import adapter as adapter_mod
    from src.skills import telegram_skill as tskill_mod

    adapter_mod._reset_for_tests()
    tskill_mod._reset_for_tests()

    captured = {}

    class _StubAdapter:
        capabilities = {Capability.TEXT, Capability.REPLY}

        async def send(self, target, content, capabilities=None, **kw):
            from src.channels.types import SendResult
            captured["target"] = target
            captured["content"] = content
            captured["reply_to_message_id"] = kw.get("reply_to_message_id")
            return SendResult(ok=True, channel="telegram", message_id="99")

    # Patch the factory to return our stub before the skill initialises.
    adapter_mod.get_telegram_adapter = lambda: _StubAdapter()
    skill = tskill_mod.get_telegram_skill()
    out = await skill.send_async(chat_id="42", text="hello",
                                  reply_to_message_id="7")
    assert out == {"ok": True, "channel": "telegram",
                   "message_id": "99", "error": ""}
    assert captured == {"target": "42", "content": "hello",
                        "reply_to_message_id": "7"}
