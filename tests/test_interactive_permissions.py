"""Tests for interactive permission prompts (focus_017 inc.1+2)."""
import threading
import time
from unittest.mock import MagicMock

import pytest


def _build_wrapper(monkeypatch):
    from src.api.runtime_wrapper import EventEmittingRuntime, TaskContext
    from src.api.events import TaskEventBus

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()
    rt._proactivity = 1
    # Shorten the wait timeout so tests run fast.
    rt.PERMISSION_PROMPT_TIMEOUT_S = 0.5

    ctx = TaskContext(bus=MagicMock(spec=TaskEventBus), task_id="t1",
                      session_id="s1")
    rt._task_contexts["t1"] = ctx
    rt._thread_task_id.value = "t1"
    return rt, ctx


def _cfg(enabled=True, policies=None):
    from src.skills.permissions import PermissionConfig
    return PermissionConfig(enabled=enabled, policies=policies or {})


# --- provider wiring ---

def test_prompt_provider_enqueues_and_blocks_until_decided(monkeypatch):
    """Simulate the UI path: enforce() queues a request, the API
    endpoint sets decision + event; enforce() unblocks with allow."""
    rt, ctx = _build_wrapper(monkeypatch)
    rt.PERMISSION_PROMPT_TIMEOUT_S = 3.0
    rt.install_permission_prompt_provider()

    from src.skills import permissions as perm

    decisions: list = []

    def ui_responder():
        # Wait briefly, then set the decision like the API endpoint does.
        for _ in range(50):
            if ctx.permission_queue:
                req = ctx.permission_queue[0]
                req.decision = "allow"
                req.remember = False
                req.event.set()
                return
            time.sleep(0.01)
    threading.Thread(target=ui_responder, daemon=True).start()

    # enforce() at proactivity 2 on destructive_remote → ASK policy.
    perm.enforce("git_skill", "commit_and_push", proactivity=2,
                  config=_cfg(enabled=True))
    # Request must have been drained from the queue.
    assert ctx.permission_queue == []


def test_prompt_provider_deny_raises(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch)
    rt.PERMISSION_PROMPT_TIMEOUT_S = 3.0
    rt.install_permission_prompt_provider()

    from src.skills import permissions as perm

    def ui_responder():
        for _ in range(50):
            if ctx.permission_queue:
                req = ctx.permission_queue[0]
                req.decision = "deny"
                req.event.set()
                return
            time.sleep(0.01)
    threading.Thread(target=ui_responder, daemon=True).start()

    with pytest.raises(perm.PermissionDenied):
        perm.enforce("git_skill", "commit_and_push", proactivity=2,
                      config=_cfg(enabled=True))


def test_prompt_provider_timeout_defaults_to_deny(monkeypatch):
    rt, ctx = _build_wrapper(monkeypatch)
    rt.PERMISSION_PROMPT_TIMEOUT_S = 0.3
    rt.install_permission_prompt_provider()

    from src.skills import permissions as perm

    started = time.time()
    with pytest.raises(perm.PermissionDenied) as exc:
        perm.enforce("git_skill", "commit_and_push", proactivity=2,
                      config=_cfg(enabled=True))
    elapsed = time.time() - started
    # Must be bounded by the timeout; the Event wait() picks it up.
    assert 0.25 < elapsed < 2.0, f"unexpected elapsed {elapsed}"
    assert "timed out" in exc.value.reason


def test_remember_persists_to_session_cache(monkeypatch, tmp_path):
    """A 'remember: True' decision writes into the session_store cache."""
    rt, ctx = _build_wrapper(monkeypatch)
    rt.PERMISSION_PROMPT_TIMEOUT_S = 3.0
    rt.install_permission_prompt_provider()

    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    # Create a session matching ctx.session_id
    data = store._load()
    data["sessions"]["s1"] = {
        "id": "s1", "index": 0, "title": "t",
        "created_at": 0, "updated_at": 0, "events": [], "task_ids": [],
        "workspace_id": None, "pinned": False,
    }
    store._save(data)

    from src.skills import permissions as perm

    def ui_responder():
        for _ in range(50):
            if ctx.permission_queue:
                req = ctx.permission_queue[0]
                req.decision = "allow"
                req.remember = True
                req.event.set()
                return
            time.sleep(0.01)
    threading.Thread(target=ui_responder, daemon=True).start()

    perm.enforce("git_skill", "commit_and_push", proactivity=2,
                  config=_cfg(enabled=True))

    # Cache must contain the decision.
    assert store.get_permission_decision("s1", "git_skill",
                                           "commit_and_push") == "allow"


def test_always_allow_makes_next_call_bypass_prompt(monkeypatch, tmp_path):
    """focus_017 inc.4 end-to-end: first ask surfaces the prompt; user
    clicks 'Always allow'; second call to the same (skill,action) in
    the same session resolves silently via the session cache — no
    second prompt."""
    rt, ctx = _build_wrapper(monkeypatch)
    rt.PERMISSION_PROMPT_TIMEOUT_S = 3.0
    rt.install_permission_prompt_provider()

    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    data = store._load()
    data["sessions"]["s1"] = {
        "id": "s1", "index": 0, "title": "t", "created_at": 0,
        "updated_at": 0, "events": [], "task_ids": [],
        "workspace_id": None, "pinned": False,
    }
    store._save(data)

    from src.skills import permissions as perm

    # Simulate runtime pipeline entry: the runtime sets the thread's
    # active session id so _cached_session_decision() can find it. In
    # production this is done during node entry; here we do it
    # explicitly once per test.
    perm.set_thread_session("s1")

    prompts_seen = {"n": 0}

    def ui_responder():
        # Respond to each prompt as it arrives. First and only firing
        # should click "Always allow".
        for _ in range(80):
            if ctx.permission_queue:
                req = ctx.permission_queue[0]
                prompts_seen["n"] += 1
                req.decision = "allow"
                req.remember = True
                req.event.set()
                return
            time.sleep(0.02)

    threading.Thread(target=ui_responder, daemon=True).start()

    # First call — provider prompts, user grants "Always allow".
    perm.enforce("git_skill", "commit_and_push", proactivity=2,
                  config=_cfg(enabled=True))

    # Second call — must NOT prompt; the session cache returns allow.
    perm.enforce("git_skill", "commit_and_push", proactivity=2,
                  config=_cfg(enabled=True))

    assert prompts_seen["n"] == 1, (
        f"expected exactly one prompt across two calls; saw "
        f"{prompts_seen['n']}"
    )
    # And the cache really has the decision persisted.
    assert store.get_permission_decision(
        "s1", "git_skill", "commit_and_push") == "allow"
    perm.set_thread_session(None)  # tidy thread-local for sibling tests


def test_install_without_ctx_returns_none_provider(monkeypatch):
    """When no thread-local context is available, the provider returns
    None (treated as no-provider → default deny)."""
    from src.api.runtime_wrapper import EventEmittingRuntime

    monkeypatch.setattr(EventEmittingRuntime, "__init__", lambda self: None)
    rt = EventEmittingRuntime()
    rt._task_contexts = {}
    rt._thread_task_id = threading.local()
    rt._ctx_lock = threading.Lock()

    rt.install_permission_prompt_provider()
    from src.skills import permissions as perm
    # No context → provider returns None → enforce raises DENY.
    with pytest.raises(perm.PermissionDenied):
        perm.enforce("git_skill", "commit_and_push", proactivity=2,
                      config=_cfg(enabled=True))
    # And make sure we clean up the global provider for subsequent tests.
    perm.set_prompt_provider(None)
