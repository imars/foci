"""Tests for src.scheduler.engine — tick loop + dispatch routing.

Uses a FakeRuntime to capture dispatch calls without pulling the real
EventEmittingRuntime (which is a heavy import).

Async tests run via asyncio.run() inside sync test bodies so we don't
depend on pytest-asyncio.
"""
import asyncio
import time
from pathlib import Path

import pytest

from src.scheduler.engine import SchedulerEngine
from src.scheduler.store import Job, JobStore
from src.skills.scheduler_skill import SchedulerSkill, SchedulerGuardrailError


# ─── Fakes ───────────────────────────────────────────────────────────────────


class FakeRuntime:
    def __init__(self):
        self.run_task_calls = []
        self.dispatch_calls = []
        self.skills = {}

    async def run_task(self, user_query, session_id=None, creator=None, generation=1):
        # Keep the "prompt" key in the recorded call for test
        # readability — the real runtime names its first param
        # user_query, not prompt.
        self.run_task_calls.append({
            "prompt": user_query,
            "session_id": session_id,
            "creator": creator,
            "generation": generation,
        })
        return "task-id-fake"

    def get_skill(self, name):
        return self.skills.get(name)

    async def dispatch_agent(self, agent_name, prompt, session_id=None,
                             creator=None, generation=1):
        self.dispatch_calls.append({
            "agent": agent_name,
            "prompt": prompt,
            "session_id": session_id,
            "creator": creator,
            "generation": generation,
        })
        return "agent-task-id"


class FakeSkill:
    def __init__(self):
        self.calls = []

    def run(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})

    async def async_run(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs, "async": True})


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def store(tmp_path: Path):
    s = JobStore(db_path=tmp_path / "scheduler.db")
    yield s
    s.close()


@pytest.fixture
def runtime():
    return FakeRuntime()


@pytest.fixture
def skill(store):
    # Lower the floor so tests can schedule sub-30s intervals.
    return SchedulerSkill(store, min_interval_seconds=1)


# ─── Helper: run one tick cycle ──────────────────────────────────────────────


async def _run_one_tick(store, runtime):
    """Start engine, let it tick, stop it. Bounded so tests never hang."""
    engine = SchedulerEngine(store, runtime, tick_seconds=0.05)
    engine.start()
    await asyncio.sleep(0.15)
    await engine.stop()


# ─── Dispatch routing ────────────────────────────────────────────────────────


def test_loki_prompt_dispatch(store, runtime, skill):
    job = skill.schedule(
        name="test",
        trigger="in 60 seconds",
        owner="session_abc",
        action_payload={"prompt": "hello world"},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert len(runtime.run_task_calls) == 1
    call = runtime.run_task_calls[0]
    assert call["prompt"] == "hello world"
    assert call["session_id"] == "session_abc"
    assert call["creator"] == f"scheduler:{job.id}"
    assert call["generation"] == 2  # child of user-gen job


def test_skill_dispatch(store, runtime, skill):
    fake = FakeSkill()
    runtime.skills["inbox"] = fake
    job = skill.schedule(
        name="check inbox",
        trigger="in 60 seconds",
        owner="system",
        action_type="skill",
        action_payload={"skill": "inbox", "method": "run",
                        "args": ["unread"], "kwargs": {"limit": 5}},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert len(fake.calls) == 1
    assert fake.calls[0]["args"] == ("unread",)
    assert fake.calls[0]["kwargs"] == {"limit": 5}


def test_skill_dispatch_async_method(store, runtime, skill):
    fake = FakeSkill()
    runtime.skills["inbox"] = fake
    job = skill.schedule(
        name="async check",
        trigger="in 60 seconds",
        owner="system",
        action_type="skill",
        action_payload={"skill": "inbox", "method": "async_run"},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert len(fake.calls) == 1
    assert fake.calls[0].get("async") is True


def test_shell_dispatch_success(store, runtime, skill, tmp_path):
    marker = tmp_path / "shell_ran"
    job = skill.schedule(
        name="deploy",
        trigger="in 60 seconds",
        owner="system",
        action_type="shell",
        action_payload={"command": f"touch {marker}", "timeout_seconds": 30},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert marker.exists(), "shell command should have run and created the marker"


def test_shell_dispatch_nonzero_exit_is_logged_not_raised(store, runtime, skill):
    # A failing command should not raise out of dispatch — the engine logs
    # it and lets the next scheduled run try again.
    job = skill.schedule(
        name="flaky",
        trigger="in 60 seconds",
        owner="system",
        action_type="shell",
        action_payload={"command": "exit 3", "timeout_seconds": 30},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    # Recurrence / bookkeeping still happens even though the command failed.
    after = store.get(job.id)
    assert after.run_count == 1


def test_shell_dispatch_missing_command_warns(store, runtime, skill):
    job = skill.schedule(
        name="bad",
        trigger="in 60 seconds",
        owner="system",
        action_type="shell",
        action_payload={},  # no command
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    after = store.get(job.id)
    assert after.run_count == 1  # marked fired, just logged a warning


def test_agent_dispatch(store, runtime, skill):
    job = skill.schedule(
        name="research",
        trigger="in 60 seconds",
        owner="session_x",
        action_type="agent",
        action_payload={"agent": "researcher", "prompt": "find news"},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert len(runtime.dispatch_calls) == 1
    assert runtime.dispatch_calls[0]["agent"] == "researcher"
    assert runtime.dispatch_calls[0]["prompt"] == "find news"


# ─── Recurring + one-shot lifecycle ──────────────────────────────────────────


def test_one_shot_disables_after_fire(store, runtime, skill):
    job = skill.schedule(
        name="once", trigger="in 60 seconds",
        owner="session_y", action_payload={"prompt": "ping"},
    )
    # Rewind BOTH next_run_at AND the canonical spec to the past so the
    # engine's rebuild-trigger step sees the one-shot as exhausted and
    # disables the job (instead of bumping next_run_at to the still-
    # future original fire time).
    store.update(
        job.id,
        next_run_at=int(time.time()) - 1,
        trigger_spec="2020-01-01T00:00:00",
    )
    asyncio.run(_run_one_tick(store, runtime))
    after = store.get(job.id)
    assert after.enabled == 0
    assert after.next_run_at == 0
    assert after.run_count == 1


def test_interval_recurs(store, runtime, skill):
    job = skill.schedule(
        name="poll", trigger="every 2s",
        owner="session_z", action_payload={"prompt": "poll"},
    )
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    after = store.get(job.id)
    assert after.enabled == 1
    assert after.run_count == 1
    assert after.next_run_at > int(time.time())


# ─── Race / safety ───────────────────────────────────────────────────────────


def test_mark_fired_before_dispatch(store, runtime, skill):
    """The store must be bumped before dispatch runs so a crash mid-run
    cannot double-fire on restart."""
    call_order = []
    job_holder: dict = {}

    async def slow_run_task(prompt, session_id=None, creator=None, generation=1):
        call_order.append(("dispatch_start", store.get(job_holder["id"]).run_count))
        await asyncio.sleep(0.05)
        call_order.append("dispatch_end")
        return "t1"

    runtime.run_task = slow_run_task  # type: ignore[assignment]

    job = skill.schedule(
        name="race", trigger="in 1 second",
        owner="session_a", action_payload={"prompt": "x"},
    )
    job_holder["id"] = job.id
    store.update(job.id, next_run_at=int(time.time()) - 1)
    asyncio.run(_run_one_tick(store, runtime))
    assert call_order
    assert call_order[0] == ("dispatch_start", 1)


# ─── SchedulerSkill guardrails ───────────────────────────────────────────────


def test_skill_rejects_below_interval_floor(store):
    skill = SchedulerSkill(store, min_interval_seconds=60)
    with pytest.raises(SchedulerGuardrailError, match="below floor"):
        skill.schedule(
            name="too fast", trigger="every 10s", owner="sess",
            action_payload={"prompt": "x"},
        )


def test_skill_rejects_over_owner_cap(store):
    skill = SchedulerSkill(store, per_owner_cap=2, min_interval_seconds=1)
    skill.schedule(name="a", trigger="@daily", owner="sess",
                   action_payload={"prompt": "x"})
    skill.schedule(name="b", trigger="@daily", owner="sess",
                   action_payload={"prompt": "y"})
    with pytest.raises(SchedulerGuardrailError, match="cap"):
        skill.schedule(name="c", trigger="@daily", owner="sess",
                       action_payload={"prompt": "z"})


def test_skill_rejects_generation_over_max(store):
    skill = SchedulerSkill(store, max_generation=2, min_interval_seconds=1)
    with pytest.raises(SchedulerGuardrailError, match="generation"):
        skill.schedule(
            name="deep", trigger="@daily", owner="sess",
            generation=3, action_payload={"prompt": "x"},
        )


def test_skill_allows_gen_2(store):
    skill = SchedulerSkill(store, max_generation=2, min_interval_seconds=1)
    job = skill.schedule(
        name="child", trigger="@daily", owner="sess",
        generation=2, action_payload={"prompt": "x"},
    )
    assert job.generation == 2


def test_skill_pause_resume(store):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@hourly", owner="sess",
                         action_payload={"prompt": "x"})
    skill.pause(job.id)
    assert skill.get(job.id).enabled == 0
    resumed = skill.resume(job.id)
    assert resumed.enabled == 1
    assert resumed.next_run_at > int(time.time())


def test_skill_update_changes_trigger(store):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@hourly", owner="sess",
                         action_payload={"prompt": "x"})
    updated = skill.update(job.id, trigger="@daily")
    assert updated.trigger_spec == "0 0 * * *"


def test_skill_cancel(store):
    skill = SchedulerSkill(store, min_interval_seconds=1)
    job = skill.schedule(name="j", trigger="@hourly", owner="sess",
                         action_payload={"prompt": "x"})
    assert skill.cancel(job.id) is True
    assert skill.get(job.id) is None
