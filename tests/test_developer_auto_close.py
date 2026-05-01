"""Tests for the auto-close-on-success behavior of Developer sticky
sessions.

Two layers:
- Unit: `_close_developer_for_task` closes matching sessions, leaves
  others, is idempotent, and tolerates a bare PARuntime.
- Integration: PARuntime.run() invokes the helper after a successful
  task — verified by mocking `graph.invoke` and the file existence
  check inside run(), so we don't need to spin up the full runtime.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.developer import DeveloperAgent
from src.runtime.pa_runtime import PARuntime


def _mock_graph(return_value):
    """Phase 3: `PARuntime.run` switched from `graph.invoke` (sync) to
    `asyncio.run(graph.ainvoke(...))` because `developer_node` is now
    async and sync `invoke` rejects async nodes. Tests that mock the
    graph need to mock `ainvoke` (async) instead of `invoke`. This
    helper builds the right shape so the diff stays mechanical."""
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value=return_value)
    return graph


@pytest.fixture
def runtime_with_developer():
    """Bare PARuntime with a real DeveloperAgent (in-memory only) so we
    can populate sessions and verify close behavior without disk."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt._update_llm_stats = MagicMock(return_value={"calls": 0})
    return rt


# ── _close_developer_for_task: unit ─────────────────────────────────────────


def test_close_matching_session(runtime_with_developer):
    rt = runtime_with_developer
    sid = rt.developer.new_session(task_slug="alpha")
    assert any(s.id == sid for s in rt.developer.list_sessions())

    closed = rt._close_developer_for_task("alpha")
    assert closed == 1
    assert all(s.id != sid for s in rt.developer.list_sessions())


def test_close_only_matching_slug(runtime_with_developer):
    rt = runtime_with_developer
    a1 = rt.developer.new_session(task_slug="alpha")
    a2 = rt.developer.new_session(task_slug="alpha")
    b = rt.developer.new_session(task_slug="beta")

    closed = rt._close_developer_for_task("alpha")
    assert closed == 2

    remaining = {s.id for s in rt.developer.list_sessions()}
    assert remaining == {b}
    assert a1 not in remaining and a2 not in remaining


def test_close_with_no_matches_returns_zero(runtime_with_developer):
    rt = runtime_with_developer
    rt.developer.new_session(task_slug="alpha")
    assert rt._close_developer_for_task("does-not-exist") == 0
    # Existing session untouched.
    assert len(rt.developer.list_sessions()) == 1


def test_close_is_idempotent(runtime_with_developer):
    rt = runtime_with_developer
    rt.developer.new_session(task_slug="alpha")
    assert rt._close_developer_for_task("alpha") == 1
    assert rt._close_developer_for_task("alpha") == 0


def test_close_ignores_sessions_with_no_task_slug(runtime_with_developer):
    """Ephemeral sessions (task_slug=None) shouldn't accidentally match
    when callers pass an empty string or None as the slug."""
    rt = runtime_with_developer
    rt.developer.new_session()  # task_slug=None
    assert rt._close_developer_for_task("") == 0
    assert len(rt.developer.list_sessions()) == 1


def test_close_tolerates_missing_developer_attribute():
    """A PARuntime constructed via __new__ in a test that doesn't need
    a developer should not crash if the helper happens to be called."""
    rt = PARuntime.__new__(PARuntime)
    # No rt.developer at all
    assert rt._close_developer_for_task("anything") == 0


# ── Integration: run() fires the close on success ───────────────────────────


def _bare_runtime_for_run_test(tmp_path):
    """Construct just enough of PARuntime for the tail of run() to
    execute. We bypass __init__ (heavy) and stub the bits run() touches
    after graph.invoke."""
    rt = PARuntime.__new__(PARuntime)
    rt.developer = DeveloperAgent()
    rt.out_dir = tmp_path
    rt.default_filename = "out.html"
    rt.memory = MagicMock()
    rt._save_llm_usage_file = MagicMock()
    rt._guaranteed_focus_write = MagicMock(
        side_effect=lambda fname, q="", slug="": tmp_path / fname,
    )
    rt._derive_filename = lambda manifest, default: "out.html"
    rt._get_target_filename = (
        lambda manifest, user_query="": "out.html"
    )
    return rt


def test_run_closes_developer_session_on_success(tmp_path):
    rt = _bare_runtime_for_run_test(tmp_path)
    sid = rt.developer.new_session(task_slug="my-task")

    # Mock the graph: returns a state that survives run()'s post-processing.
    final_state = {
        "task_slug": "my-task",
        "messages": [],
        "llm_stats": {"calls": 1},
        "output_version": 0,
    }
    rt.graph = _mock_graph(final_state)

    initial_state = {"task_slug": "my-task", "task_id": "t1", "messages": []}
    result = rt.run(initial_state)

    assert result["success"] is True
    # Session closed → moved out of the active registry.
    assert all(s.id != sid for s in rt.developer.list_sessions())


def test_run_does_not_close_sessions_for_other_tasks(tmp_path):
    rt = _bare_runtime_for_run_test(tmp_path)
    sid_target = rt.developer.new_session(task_slug="target-task")
    sid_other = rt.developer.new_session(task_slug="other-task")

    final_state = {
        "task_slug": "target-task",
        "messages": [],
        "llm_stats": {"calls": 1},
    }
    rt.graph = _mock_graph(final_state)

    rt.run({"task_slug": "target-task", "task_id": "t1", "messages": []})

    remaining = {s.id for s in rt.developer.list_sessions()}
    assert sid_target not in remaining
    assert sid_other in remaining


def test_run_skips_close_when_task_slug_unset(tmp_path):
    """No task_slug → nothing to scope the close to → leave sessions
    alone (the fallback file-write path still fires success=True, but
    we don't want to nuke sessions for a slug that wasn't bound)."""
    rt = _bare_runtime_for_run_test(tmp_path)
    sid = rt.developer.new_session(task_slug="some-task")

    final_state = {
        "messages": [],
        "llm_stats": {"calls": 1},
    }
    rt.graph = _mock_graph(final_state)

    rt.run({"task_id": "t1", "messages": []})

    # Session for "some-task" untouched.
    assert any(s.id == sid for s in rt.developer.list_sessions())


def test_run_archives_session_to_disk_on_success(tmp_path):
    """End-to-end through the persistence layer: a successful run
    should leave the session JSON under <slug>/_archive/, not in the
    active <slug>/ directory."""
    data_dir = tmp_path / "developer-data"
    rt = _bare_runtime_for_run_test(tmp_path)
    rt.developer = DeveloperAgent(data_dir=data_dir)
    sid = rt.developer.new_session(task_slug="my-task")

    active_path = data_dir / "my-task" / f"{sid}.json"
    archive_path = data_dir / "my-task" / "_archive" / f"{sid}.json"
    assert active_path.exists() and not archive_path.exists()

    final_state = {
        "task_slug": "my-task",
        "messages": [],
        "llm_stats": {"calls": 1},
    }
    rt.graph = _mock_graph(final_state)

    rt.run({"task_slug": "my-task", "task_id": "t1", "messages": []})

    assert not active_path.exists(), "active session JSON should be gone"
    assert archive_path.exists(), "session should be archived"
