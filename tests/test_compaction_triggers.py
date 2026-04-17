"""Tests for semantic compaction triggers (focus_015 increment 5)."""
import threading
import time

import pytest


@pytest.fixture
def fresh_memory(tmp_path, monkeypatch):
    from src.memory import simple_memory as sm_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None
    mem = sm_mod.SimpleMemory()
    yield mem
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None


def _cfg(**overrides):
    defaults = {
        "enabled": False, "threshold_n": 50, "keep_recent_n": 20,
        "min_summarise_n": 10, "on_session_stop": False,
        "every_n_messages": 0,
    }
    defaults.update(overrides)
    return defaults


# --- on_session_stop ---

def test_on_session_stop_is_noop_when_compaction_disabled(fresh_memory, monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=False, on_session_stop=True))
    monkeypatch.setattr(fresh_memory, "maybe_compact",
                        lambda *a, **kw: called.__setitem__("n", called["n"] + 1))

    fresh_memory.trigger_on_session_stop()
    time.sleep(0.1)
    assert called["n"] == 0  # flag disabled dominates


def test_on_session_stop_is_noop_when_trigger_off(fresh_memory, monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=True, on_session_stop=False))
    monkeypatch.setattr(fresh_memory, "maybe_compact",
                        lambda *a, **kw: called.__setitem__("n", called["n"] + 1))

    fresh_memory.trigger_on_session_stop()
    time.sleep(0.1)
    assert called["n"] == 0


def test_on_session_stop_fires_on_background_thread(fresh_memory, monkeypatch):
    called_on_thread = {}
    main_thread_id = threading.get_ident()

    def fake_compact(*args, **kwargs):
        called_on_thread["tid"] = threading.get_ident()

    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=True, on_session_stop=True))
    monkeypatch.setattr(fresh_memory, "maybe_compact", fake_compact)

    fresh_memory.trigger_on_session_stop()
    time.sleep(0.2)
    assert "tid" in called_on_thread, "maybe_compact never ran"
    # The non-negotiable: must run off the caller's thread.
    assert called_on_thread["tid"] != main_thread_id


# --- every_n_messages ---

def test_every_n_noop_when_not_configured(fresh_memory, monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=True, every_n_messages=0))
    monkeypatch.setattr(fresh_memory, "maybe_compact",
                        lambda *a, **kw: called.__setitem__("n", called["n"] + 1))

    for i in range(30):
        fresh_memory.add_message({"type": "human", "content": f"m{i}"})
    time.sleep(0.1)
    assert called["n"] == 0


def test_every_n_fires_on_crossings_only(fresh_memory, monkeypatch):
    fires = []
    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=True, every_n_messages=10))
    monkeypatch.setattr(fresh_memory, "maybe_compact",
                        lambda *a, **kw: fires.append(time.time()))

    for i in range(25):
        fresh_memory.add_message({"type": "human", "content": f"m{i}"})
    # Background threads need a moment to land
    time.sleep(0.3)
    # 10 and 20 are crossings; 25th message not yet a crossing.
    assert len(fires) == 2


def test_every_n_runs_on_background_thread(fresh_memory, monkeypatch):
    seen_tids = []
    main_tid = threading.get_ident()

    def fake_compact(*a, **kw):
        seen_tids.append(threading.get_ident())

    monkeypatch.setattr(fresh_memory, "_compaction_config",
                        lambda: _cfg(enabled=True, every_n_messages=5))
    monkeypatch.setattr(fresh_memory, "maybe_compact", fake_compact)

    for i in range(10):
        fresh_memory.add_message({"type": "human", "content": f"m{i}"})
    time.sleep(0.3)
    assert len(seen_tids) == 2
    assert all(tid != main_tid for tid in seen_tids)


# --- flag-off default is honest baseline ---

def test_default_config_has_all_triggers_off(fresh_memory):
    cfg = fresh_memory._compaction_config()
    assert cfg["enabled"] is False
    assert cfg["on_session_stop"] is False
    assert cfg["every_n_messages"] == 0
