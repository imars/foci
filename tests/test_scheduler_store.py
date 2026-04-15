"""Tests for src.scheduler.store — SQLite job store."""
import time
from pathlib import Path

import pytest

from src.scheduler.store import Job, JobStore


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    s = JobStore(db_path=tmp_path / "scheduler.db")
    yield s
    s.close()


def _make_job(**overrides) -> Job:
    defaults = dict(
        id="",
        owner="session_abc",
        creator="user",
        name="test job",
        description="",
        trigger_type="cron",
        trigger_spec="0 9 * * *",
        next_run_at=int(time.time()) + 60,
        action_type="loki_prompt",
        action_payload={"prompt": "hello"},
    )
    defaults.update(overrides)
    return Job(**defaults)


# ─── Basic CRUD ──────────────────────────────────────────────────────────────


def test_insert_assigns_id_and_created_at(store):
    job = store.insert(_make_job())
    assert job.id
    assert len(job.id) == 32  # hex uuid
    assert job.created_at > 0


def test_insert_respects_explicit_id(store):
    job = store.insert(_make_job(id="fixed-id-1"))
    assert job.id == "fixed-id-1"
    assert store.get("fixed-id-1").id == "fixed-id-1"


def test_get_missing_returns_none(store):
    assert store.get("does-not-exist") is None


def test_list_empty(store):
    assert store.list() == []


def test_list_filters_owner(store):
    store.insert(_make_job(owner="alice"))
    store.insert(_make_job(owner="bob"))
    store.insert(_make_job(owner="alice"))
    alice_jobs = store.list(owner="alice")
    assert len(alice_jobs) == 2
    assert all(j.owner == "alice" for j in alice_jobs)


def test_list_filters_enabled(store):
    store.insert(_make_job(enabled=1))
    store.insert(_make_job(enabled=0))
    assert len(store.list(enabled=True)) == 1
    assert len(store.list(enabled=False)) == 1


def test_list_filters_creator(store):
    store.insert(_make_job(creator="loki"))
    store.insert(_make_job(creator="user"))
    assert len(store.list(creator="loki")) == 1


def test_list_ordered_by_next_run_at(store):
    store.insert(_make_job(name="later", next_run_at=2000))
    store.insert(_make_job(name="sooner", next_run_at=1000))
    store.insert(_make_job(name="latest", next_run_at=3000))
    jobs = store.list()
    assert [j.name for j in jobs] == ["sooner", "later", "latest"]


# ─── due() ───────────────────────────────────────────────────────────────────


def test_due_returns_only_due_enabled_jobs(store):
    now = 10_000
    store.insert(_make_job(name="past", next_run_at=9_000))
    store.insert(_make_job(name="now",  next_run_at=10_000))
    store.insert(_make_job(name="future", next_run_at=11_000))
    store.insert(_make_job(name="past-disabled", next_run_at=9_000, enabled=0))
    due = store.due(now)
    names = {j.name for j in due}
    assert names == {"past", "now"}


def test_due_ignores_zero_next_run_at(store):
    store.insert(_make_job(name="disabled", next_run_at=0))
    assert store.due(now_unix=int(time.time())) == []


def test_due_ordered_and_limited(store):
    for i, ts in enumerate([500, 100, 300, 200, 400]):
        store.insert(_make_job(name=f"j{i}", next_run_at=ts))
    due = store.due(now_unix=1000, limit=3)
    assert [j.next_run_at for j in due] == [100, 200, 300]


# ─── update() ────────────────────────────────────────────────────────────────


def test_update_basic(store):
    job = store.insert(_make_job(name="old"))
    updated = store.update(job.id, name="new", description="changed")
    assert updated.name == "new"
    assert updated.description == "changed"


def test_update_enabled_bool_coerced(store):
    job = store.insert(_make_job(enabled=1))
    store.update(job.id, enabled=False)
    assert store.get(job.id).enabled == 0
    store.update(job.id, enabled=True)
    assert store.get(job.id).enabled == 1


def test_update_action_payload_serialises(store):
    job = store.insert(_make_job())
    store.update(job.id, action_payload={"prompt": "bye", "k": 42})
    assert store.get(job.id).action_payload == {"prompt": "bye", "k": 42}


def test_update_rejects_unknown_field(store):
    job = store.insert(_make_job())
    with pytest.raises(ValueError):
        store.update(job.id, definitely_not_a_field="x")


def test_update_missing_job_returns_none(store):
    assert store.update("nope", name="x") is None


# ─── delete() ────────────────────────────────────────────────────────────────


def test_delete(store):
    job = store.insert(_make_job())
    assert store.delete(job.id) is True
    assert store.get(job.id) is None
    assert store.delete(job.id) is False


# ─── count_active() ──────────────────────────────────────────────────────────


def test_count_active(store):
    store.insert(_make_job(owner="alice", enabled=1))
    store.insert(_make_job(owner="alice", enabled=1))
    store.insert(_make_job(owner="alice", enabled=0))
    store.insert(_make_job(owner="bob",   enabled=1))
    assert store.count_active("alice") == 2
    assert store.count_active("bob") == 1


# ─── mark_fired() ────────────────────────────────────────────────────────────


def test_mark_fired_recurring(store):
    job = store.insert(_make_job(next_run_at=1000))
    updated = store.mark_fired(job.id, fired_at=1001, next_run_at=2000)
    assert updated.run_count == 1
    assert updated.last_run_at == 1001
    assert updated.next_run_at == 2000
    assert updated.enabled == 1


def test_mark_fired_one_shot_disables(store):
    job = store.insert(_make_job(trigger_type="once", next_run_at=1000))
    updated = store.mark_fired(job.id, fired_at=1001, next_run_at=None)
    assert updated.enabled == 0
    assert updated.next_run_at == 0
    assert updated.run_count == 1


def test_mark_fired_hits_max_runs(store):
    job = store.insert(_make_job(max_runs=3, run_count=2, next_run_at=1000))
    updated = store.mark_fired(job.id, fired_at=1001, next_run_at=2000)
    assert updated.run_count == 3
    assert updated.enabled == 0  # hit max → disabled even though caller gave a next
    assert updated.next_run_at == 0


def test_mark_fired_multiple_recurring(store):
    job = store.insert(_make_job(next_run_at=1000))
    store.mark_fired(job.id, 1001, 2000)
    store.mark_fired(job.id, 2001, 3000)
    final = store.mark_fired(job.id, 3001, 4000)
    assert final.run_count == 3
    assert final.next_run_at == 4000


def test_mark_fired_missing_job(store):
    assert store.mark_fired("nope", 100, 200) is None


# ─── Round-trip + metadata ───────────────────────────────────────────────────


def test_round_trip_preserves_metadata(store):
    job = store.insert(
        _make_job(
            metadata={"tags": ["inbox", "daily"], "notify": "email"},
            action_payload={"prompt": "summarize", "limit": 10},
        )
    )
    loaded = store.get(job.id)
    assert loaded.metadata == {"tags": ["inbox", "daily"], "notify": "email"}
    assert loaded.action_payload == {"prompt": "summarize", "limit": 10}


def test_persistence_across_store_instances(tmp_path):
    db = tmp_path / "persist.db"
    s1 = JobStore(db_path=db)
    s1.insert(_make_job(id="persisted", name="survives"))
    s1.close()
    s2 = JobStore(db_path=db)
    try:
        assert s2.get("persisted").name == "survives"
    finally:
        s2.close()
