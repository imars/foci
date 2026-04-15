"""Tests for Loki temporal intent: LokiActionPlan.schedule field and
runtime._apply_schedule_intent.

The planner test exercises only the parse path (no LLM call) by feeding
a pre-baked JSON response through _parse_plan. The runtime test builds
a minimal EventEmittingRuntime substitute and calls the helper directly.
"""
from pathlib import Path

import pytest

from src.api.loki_planner import LokiActionPlan, _parse_plan
from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill


# ─── Planner: LokiActionPlan.schedule parsing ────────────────────────────────


def test_plan_parses_schedule_field():
    json_response = """
    {
      "reply": "Okay — I'll check your inbox every 15 minutes.",
      "actions": [],
      "notes": [],
      "defer": [],
      "run_pipeline": false,
      "set_proactivity": null,
      "model_preference": null,
      "coding_mode": null,
      "schedule": {
        "name": "poll inbox",
        "trigger": "every 15m",
        "action_type": "loki_prompt",
        "action_payload": {"prompt": "check my email for anything urgent"},
        "description": "recurring inbox check"
      }
    }
    """
    plan = _parse_plan(json_response)
    assert isinstance(plan, LokiActionPlan)
    assert plan.schedule is not None
    assert plan.schedule["name"] == "poll inbox"
    assert plan.schedule["trigger"] == "every 15m"
    assert plan.schedule["action_payload"]["prompt"] == "check my email for anything urgent"


def test_plan_parses_missing_schedule_as_none():
    json_response = """
    {
      "reply": "sure",
      "actions": [],
      "notes": [],
      "defer": [],
      "run_pipeline": false
    }
    """
    plan = _parse_plan(json_response)
    assert plan.schedule is None


def test_plan_parses_explicit_null_schedule():
    json_response = """
    {"reply": "hi", "schedule": null}
    """
    plan = _parse_plan(json_response)
    assert plan.schedule is None


def test_plan_schedule_non_dict_ignored():
    """Defensive: LLM sometimes emits wrong types for optional fields."""
    json_response = """
    {"reply": "hi", "schedule": "not a dict"}
    """
    plan = _parse_plan(json_response)
    assert plan.schedule is None


# ─── Runtime helper: _apply_schedule_intent ──────────────────────────────────


class _MiniRuntime:
    """Enough of EventEmittingRuntime to exercise _apply_schedule_intent.

    We don't import EventEmittingRuntime here because its __init__ starts
    the whole PARuntime stack. The helper under test is pure and only
    depends on self._scheduler_skill.
    """

    def __init__(self, store: JobStore):
        self._scheduler_skill = SchedulerSkill(store, min_interval_seconds=1)

    # Grab the real method off the class so we test the actual logic.
    from src.api.runtime_wrapper import EventEmittingRuntime as _ER
    _apply_schedule_intent = _ER._apply_schedule_intent


@pytest.fixture
def rt(tmp_path: Path):
    store = JobStore(db_path=tmp_path / "sched.db")
    yield _MiniRuntime(store)
    store.close()


def test_apply_creates_job_with_explicit_payload(rt):
    schedule = {
        "name": "inbox poll",
        "trigger": "every 15m",
        "action_type": "loki_prompt",
        "action_payload": {"prompt": "check for urgent mail"},
        "description": "recurring",
    }
    job = rt._apply_schedule_intent(
        schedule, session_id="session_a", user_prompt="anything about"
    )
    assert job.name == "inbox poll"
    assert job.owner == "session_a"
    assert job.creator == "loki"
    assert job.trigger_type == "interval"
    assert job.trigger_spec == "every 900s"
    assert job.action_payload["prompt"] == "check for urgent mail"


def test_apply_falls_back_to_user_prompt_for_payload(rt):
    """If Loki forgets to include a payload prompt, reuse the user's
    own message so the fired job does something sensible."""
    schedule = {"name": "morning brief", "trigger": "@daily"}
    job = rt._apply_schedule_intent(
        schedule, session_id="session_b",
        user_prompt="summarise overnight emails each morning",
    )
    assert job.action_payload["prompt"] == "summarise overnight emails each morning"


def test_apply_rejects_missing_trigger(rt):
    with pytest.raises(ValueError, match="trigger"):
        rt._apply_schedule_intent(
            {"name": "no trigger"}, session_id="s", user_prompt="x"
        )


def test_apply_uses_system_owner_when_no_session(rt):
    job = rt._apply_schedule_intent(
        {"name": "sys job", "trigger": "@hourly"},
        session_id=None, user_prompt="background work",
    )
    assert job.owner == "system"


def test_apply_truncates_long_name(rt):
    long_name = "x" * 500
    job = rt._apply_schedule_intent(
        {"name": long_name, "trigger": "@daily"},
        session_id="s", user_prompt="p",
    )
    assert len(job.name) <= 100
