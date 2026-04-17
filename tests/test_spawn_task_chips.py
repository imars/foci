"""Tests for spawn-task chips (focus_014 increment 2)."""
import pytest


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    store = ss_mod.SessionStore()
    yield store
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


def test_list_chips_missing_session_returns_none(fresh_store):
    assert fresh_store.list_chips("no-such") is None


def test_add_and_list_chip_roundtrip(fresh_store):
    s = fresh_store.create(title="main")
    chip = fresh_store.add_chip(
        s["id"], title="Fix dead config",
        tldr="Remove unused flag X",
        prompt="In src/config/x.py remove the unused `legacy_flag` option.",
    )
    assert chip is not None
    assert chip["status"] == "pending"
    listed = fresh_store.list_chips(s["id"])
    assert len(listed) == 1
    assert listed[0]["id"] == chip["id"]


def test_add_chip_rejects_empty_title_or_prompt(fresh_store):
    s = fresh_store.create()
    assert fresh_store.add_chip(s["id"], "", "t", "x") is None
    assert fresh_store.add_chip(s["id"], "x", "t", "") is None
    assert fresh_store.add_chip(s["id"], "   ", "t", "x") is None
    assert fresh_store.list_chips(s["id"]) == []


def test_chip_title_and_tldr_are_bounded(fresh_store):
    s = fresh_store.create()
    chip = fresh_store.add_chip(
        s["id"],
        title="a" * 200,
        tldr="b" * 1000,
        prompt="do the thing",
    )
    assert len(chip["title"]) <= 60
    assert len(chip["tldr"]) <= 240


def test_dismiss_chip_transitions_status(fresh_store):
    s = fresh_store.create()
    chip = fresh_store.add_chip(s["id"], "t", "x", "p")
    updated = fresh_store.dismiss_chip(s["id"], chip["id"])
    assert updated["status"] == "dismissed"
    # list reflects the new status
    listed = fresh_store.list_chips(s["id"])
    assert listed[0]["status"] == "dismissed"


def test_accept_chip_records_branch_and_session(fresh_store):
    s = fresh_store.create()
    chip = fresh_store.add_chip(s["id"], "t", "x", "p")
    updated = fresh_store.accept_chip(
        s["id"], chip["id"],
        branch="claude/chip-abc",
        new_session_id="new-sid",
        worktree_path="/tmp/wt",
    )
    assert updated["status"] == "accepted"
    assert updated["accepted_branch"] == "claude/chip-abc"
    assert updated["accepted_session_id"] == "new-sid"
    assert updated["accepted_worktree"] == "/tmp/wt"


def test_mark_completed(fresh_store):
    s = fresh_store.create()
    chip = fresh_store.add_chip(s["id"], "t", "x", "p")
    done = fresh_store.mark_chip_completed(s["id"], chip["id"])
    assert done["status"] == "completed"


def test_chips_persist_across_store_reload(fresh_store):
    s = fresh_store.create()
    fresh_store.add_chip(s["id"], "persisted", "still here", "do work")

    from src.memory import session_store as ss_mod
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    reloaded = ss_mod.SessionStore()
    chips = reloaded.list_chips(s["id"])
    assert len(chips) == 1
    assert chips[0]["title"] == "persisted"


def test_update_missing_chip_returns_none(fresh_store):
    s = fresh_store.create()
    assert fresh_store.dismiss_chip(s["id"], "nope") is None
    assert fresh_store.mark_chip_completed(s["id"], "nope") is None
