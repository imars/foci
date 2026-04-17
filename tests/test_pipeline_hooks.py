"""Tests for pipeline hooks dispatcher (focus_013 increment 1)."""
import os
import time

import pytest


@pytest.fixture(autouse=True)
def reset_hook_cache():
    from src.runtime import hooks as hooks_mod
    hooks_mod.reset_cache_for_tests()
    yield
    hooks_mod.reset_cache_for_tests()


@pytest.fixture
def hooks_config(tmp_path, monkeypatch):
    """Factory that writes a hooks.yaml under a temp config path."""
    def write(hook_block: dict) -> None:
        from src.runtime import hooks as hooks_mod
        cfg = tmp_path / "config.yaml"
        import yaml
        cfg.write_text(yaml.dump({"hooks": hook_block}))
        monkeypatch.setattr(hooks_mod, "_resolve_config_path", lambda: cfg)
        hooks_mod.reset_cache_for_tests()
    return write


# --- default (no hooks configured) is zero-cost ---

def test_no_hooks_configured_is_fast_noop(hooks_config):
    hooks_config({})  # empty hooks section
    from src.runtime import hooks as hooks_mod
    start = time.perf_counter()
    for _ in range(1000):
        hooks_mod.dispatch("on_step_start", {"agent": "planner"})
    elapsed_ms = (time.perf_counter() - start) * 1000
    # Non-negotiable floor: <50ms per event p99 when unconfigured. We
    # verify fleet average is comfortably under that.
    assert elapsed_ms / 1000 < 5.0, f"avg per dispatch was {elapsed_ms/1000:.3f}ms"


def test_unknown_event_is_ignored(hooks_config):
    hooks_config({"on_step_start": "echo hi"})
    from src.runtime import hooks as hooks_mod
    threads = hooks_mod.dispatch("on_nonsense", {})
    assert threads == []


# --- hook runs and captures output ---

def test_sync_hook_execution_captures_stdout(hooks_config, tmp_path):
    marker = tmp_path / "marker.txt"
    hooks_config({
        "on_step_start": f'echo "from $FOCI_AGENT" > {marker}'
    })
    from src.runtime import hooks as hooks_mod
    hooks_mod.dispatch(
        "on_step_start",
        {"agent": "planner", "task_id": "t1", "session_id": "s1"},
        _sync=True,
    )
    assert marker.exists()
    assert marker.read_text().strip() == "from planner"


def test_async_hook_spawns_daemon_thread(hooks_config, tmp_path):
    sentinel = tmp_path / "done.txt"
    hooks_config({"on_focus_complete": f"sleep 0.1 && echo ok > {sentinel}"})
    from src.runtime import hooks as hooks_mod
    threads = hooks_mod.dispatch("on_focus_complete", {"task_id": "t"})
    assert len(threads) == 1
    assert threads[0].is_alive() or sentinel.exists()
    for t in threads:
        t.join(timeout=3)
    assert sentinel.exists()


# --- timeout enforcement (the 10s ceiling) ---

def test_hanging_hook_is_bounded_by_timeout(hooks_config, monkeypatch):
    from src.runtime import hooks as hooks_mod
    # Patch the class-level constant so this test doesn't need 10s.
    monkeypatch.setattr(hooks_mod, "HOOK_TIMEOUT_S", 1)
    hooks_config({"on_step_start": "sleep 30"})

    start = time.time()
    hooks_mod.dispatch("on_step_start", {}, _sync=True)
    elapsed = time.time() - start
    assert elapsed < 3.5, f"timeout didn't fire — took {elapsed:.1f}s"


# --- event-type translation from PipelineEvent → hook name ---

def test_maybe_dispatch_translates_agent_start(hooks_config, tmp_path):
    marker = tmp_path / "step.txt"
    hooks_config({"on_step_start": f"echo step > {marker}"})
    from src.runtime import hooks as hooks_mod

    threads = []
    # Replace dispatch with a capturing stub so we can assert translation
    # without actually shelling out.
    captured = []

    def capture(event, context=None, *, _sync=False):
        captured.append((event, context))
        return []

    import types
    monkey = types.SimpleNamespace()
    monkey.dispatch = hooks_mod.dispatch
    hooks_mod.dispatch = capture  # type: ignore[assignment]
    try:
        hooks_mod.maybe_dispatch_from_event(
            event_type="agent_start", agent="coder",
            metadata={"step_index": 2},
            task_id="t", session_id="s",
        )
    finally:
        hooks_mod.dispatch = monkey.dispatch  # restore

    assert captured and captured[0][0] == "on_step_start"
    assert captured[0][1]["agent"] == "coder"
    assert captured[0][1]["task_id"] == "t"


def test_maybe_dispatch_translates_tester_fail(monkeypatch):
    from src.runtime import hooks as hooks_mod
    captured = []

    def capture(event, context=None, *, _sync=False):
        captured.append((event, context))
        return []

    monkeypatch.setattr(hooks_mod, "dispatch", capture)
    hooks_mod.maybe_dispatch_from_event(
        event_type="agent_message", agent="tester",
        metadata={"success": False, "next_role": "coder"},
        task_id="t",
    )
    assert captured and captured[0][0] == "on_tester_fail"


def test_maybe_dispatch_translates_task_complete(monkeypatch):
    from src.runtime import hooks as hooks_mod
    captured = []

    def capture(event, context=None, *, _sync=False):
        captured.append((event, context))
        return []

    monkeypatch.setattr(hooks_mod, "dispatch", capture)
    hooks_mod.maybe_dispatch_from_event(
        event_type="task_complete", agent="system",
        metadata={"success": True, "task_id": "abc"},
        task_id="abc",
    )
    assert captured and captured[0][0] == "on_focus_complete"


def test_maybe_dispatch_ignores_unrelated_events(monkeypatch):
    from src.runtime import hooks as hooks_mod
    captured = []

    def capture(event, context=None, *, _sync=False):
        captured.append((event, context))
        return []

    monkeypatch.setattr(hooks_mod, "dispatch", capture)
    hooks_mod.maybe_dispatch_from_event(
        event_type="agent_message", agent="planner",
        metadata={"success": True},
        task_id="t",
    )
    assert captured == []


# --- env vars propagated ---

def test_hook_receives_foci_env_vars(hooks_config, tmp_path):
    out = tmp_path / "env.txt"
    hooks_config({
        "on_step_start": f"printenv | grep -E '^FOCI_' | sort > {out}"
    })
    from src.runtime import hooks as hooks_mod
    hooks_mod.dispatch(
        "on_step_start",
        {"agent": "coder", "task_id": "xyz", "session_id": "s9", "phase": "build"},
        _sync=True,
    )
    env = out.read_text()
    assert "FOCI_AGENT=coder" in env
    assert "FOCI_EVENT=on_step_start" in env
    assert "FOCI_TASK_ID=xyz" in env
    assert "FOCI_SESSION_ID=s9" in env
    assert "FOCI_PHASE=build" in env
