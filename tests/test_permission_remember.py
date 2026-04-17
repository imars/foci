"""Tests for persisted ASK decisions (focus_015 increment 6)."""
import pytest


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    yield ss_mod.SessionStore()
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


def _cfg(enabled=True, policies=None):
    from src.skills.permissions import PermissionConfig
    return PermissionConfig(enabled=enabled, policies=policies or {})


# --- store primitives ---

def test_set_and_get_permission_decision_roundtrip(fresh_store):
    s = fresh_store.create()
    assert fresh_store.set_permission_decision(
        s["id"], "git_skill", "commit_and_push", "allow") is True
    assert fresh_store.get_permission_decision(
        s["id"], "git_skill", "commit_and_push") == "allow"


def test_get_decision_missing_session_is_none(fresh_store):
    assert fresh_store.get_permission_decision(
        "nope", "git_skill", "commit_and_push") is None


def test_get_decision_unset_key_is_none(fresh_store):
    s = fresh_store.create()
    assert fresh_store.get_permission_decision(
        s["id"], "git_skill", "commit_and_push") is None


def test_clear_permission_decisions(fresh_store):
    s = fresh_store.create()
    fresh_store.set_permission_decision(s["id"], "a", "b", "allow")
    fresh_store.set_permission_decision(s["id"], "c", "d", "deny")
    assert fresh_store.clear_permission_decisions(s["id"]) is True
    assert fresh_store.get_permission_decision(s["id"], "a", "b") is None
    assert fresh_store.get_permission_decision(s["id"], "c", "d") is None


def test_decisions_are_session_scoped(fresh_store):
    s1 = fresh_store.create(title="a")
    s2 = fresh_store.create(title="b")
    fresh_store.set_permission_decision(s1["id"], "git", "push", "allow")
    assert fresh_store.get_permission_decision(s1["id"], "git", "push") == "allow"
    # Different session must not see the decision.
    assert fresh_store.get_permission_decision(s2["id"], "git", "push") is None


# --- permissions module: remember=True persists through the cache ---

def test_ack_with_remember_persists_to_session(fresh_store, monkeypatch):
    from src.skills import permissions as perm

    s = fresh_store.create()
    perm.set_thread_session(s["id"])
    try:
        perm.ack("git_skill", "commit_and_push", remember=True)
        assert fresh_store.get_permission_decision(
            s["id"], "git_skill", "commit_and_push") == "allow"
    finally:
        perm.set_thread_session(None)


def test_enforce_consults_session_cache_before_deny(fresh_store, monkeypatch):
    from src.skills import permissions as perm

    s = fresh_store.create()
    # Persist an allow decision for an action that would otherwise deny
    # at proactivity 0 (destructive_remote).
    fresh_store.set_permission_decision(
        s["id"], "git_skill", "commit_and_push", "allow")
    perm.set_thread_session(s["id"])
    try:
        # No exception = ALLOW path taken via remembered decision.
        perm.enforce("git_skill", "commit_and_push",
                      proactivity=2,  # preset would be ASK at destructive_remote
                      config=_cfg(enabled=True))
    finally:
        perm.set_thread_session(None)


def test_session_cached_deny_is_final(fresh_store, monkeypatch):
    from src.skills import permissions as perm

    s = fresh_store.create()
    fresh_store.set_permission_decision(
        s["id"], "git_skill", "commit_and_push", "deny")
    perm.set_thread_session(s["id"])
    try:
        # Even with a thread-local ack, a remembered deny must win.
        perm.ack("git_skill", "commit_and_push")
        with pytest.raises(perm.PermissionDenied) as exc:
            perm.enforce("git_skill", "commit_and_push",
                          proactivity=3,  # root would otherwise allow
                          config=_cfg(enabled=True))
        assert "session-cached" in exc.value.reason
    finally:
        perm.set_thread_session(None)


def test_new_session_starts_fresh(fresh_store, monkeypatch):
    from src.skills import permissions as perm

    s1 = fresh_store.create(title="a")
    fresh_store.set_permission_decision(
        s1["id"], "git_skill", "commit_and_push", "allow")

    # Now switch to a brand-new session — cache should not leak.
    s2 = fresh_store.create(title="b")
    perm.set_thread_session(s2["id"])
    try:
        with pytest.raises(perm.PermissionDenied):
            perm.enforce("git_skill", "commit_and_push",
                          proactivity=0,
                          config=_cfg(enabled=True))
    finally:
        perm.set_thread_session(None)


def test_remember_without_session_is_thread_local_only(fresh_store, monkeypatch):
    """If no session context is set, remember=True still records the
    thread-local one-shot ack but persists nothing — matches spec."""
    from src.skills import permissions as perm

    perm.set_thread_session(None)
    perm.ack("git_skill", "commit_and_push", remember=True)
    # First call consumes the one-shot.
    perm.enforce("git_skill", "commit_and_push", proactivity=2,
                  config=_cfg(enabled=True))
    # Second call with no ack/cache → denies.
    with pytest.raises(perm.PermissionDenied):
        perm.enforce("git_skill", "commit_and_push", proactivity=2,
                      config=_cfg(enabled=True))
