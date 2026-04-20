"""Sub-project field on observation events (M1 multi-page).

Design anchor: ``docs/design/per_concept_sub_projects.md`` §7 M1 task 7
— every per-page pipeline run writes its events with ``sub_project``
populated, composition writes with ``sub_project="composition"``, and
downstream miners can group by ``(project_slug, sub_project)``.

Covers:
- The dataclass carries a ``sub_project: Optional[str]`` field
  additively (schema_version stays >= 2; no required fields added).
- ``record()`` accepts the kwarg and round-trips it through JSONL.
- ``record()`` pulls ``sub_project`` from ``call_context`` when the
  caller didn't pass it explicitly — this is the hot path for L2
  agent records (architect/coder/tester emit `record()` without
  knowing about M1 orchestration).
- Back-compat: events written without ``sub_project`` parse cleanly
  and the field defaults to None.
"""
from __future__ import annotations

import json

import pytest

from src.observation import (
    EventType,
    Layer,
    Observation,
    ObservationWriter,
    record,
    reset_default_writer,
    set_default_writer,
)
from src.observation.call_context import call_context


@pytest.fixture
def tmp_writer(tmp_path):
    w = ObservationWriter(root=tmp_path)
    set_default_writer(w)
    yield w
    reset_default_writer()


def _read_events(writer: ObservationWriter) -> list[dict]:
    path = writer.path_for()
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_observation_dataclass_has_sub_project_field_defaulting_none():
    obs = Observation(
        timestamp="2026-04-20T00:00:00Z",
        layer=Layer.L2.value,
        event_type=EventType.CODER_RUN.value,
    )
    assert obs.sub_project is None


def test_record_accepts_sub_project_kwarg(tmp_writer):
    record(
        Layer.L2, EventType.CODER_RUN,
        session_id="s1", turn_id="t1",
        project_slug="portfolio",
        sub_project="home",
        payload={"tokens": 42},
    )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["sub_project"] == "home"
    assert events[0]["project_slug"] == "portfolio"


def test_record_picks_sub_project_from_call_context(tmp_writer):
    """The hot path: L2 agent code calls record() without knowing
    about multi-page orchestration. The fan-out orchestrator wraps the
    inner pipeline invocation in call_context(sub_project=...); deep
    record() calls must pull the slug without explicit plumbing."""
    with call_context(sub_project="about"):
        record(
            Layer.L2, EventType.TESTER_VERDICT,
            session_id="s1", turn_id="t1",
            project_slug="portfolio",
            payload={"verdict": "pass"},
        )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["sub_project"] == "about"


def test_record_explicit_sub_project_wins_over_context(tmp_writer):
    """Explicit kwarg is authoritative — the orchestrator's per-run
    wrapping is a default, not an override. Composition-step callers
    that pass ``sub_project="composition"`` directly must win."""
    with call_context(sub_project="home"):
        record(
            Layer.L2, EventType.COMPOSITION_STEP,
            session_id="s1", turn_id="t1",
            project_slug="portfolio",
            sub_project="composition",
            payload={},
        )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["sub_project"] == "composition"


def test_record_without_sub_project_writes_null(tmp_writer):
    record(
        Layer.L1, EventType.USER_UTTERANCE,
        session_id="s1", turn_id="t1",
        payload={},
    )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["sub_project"] is None


def test_from_json_backcompat_without_sub_project_field():
    """Old records (pre-M1) won't have the key. New readers should
    still parse them — Observation.from_json is just a json.loads +
    dataclass init, so a missing key should carry the dataclass
    default (None)."""
    legacy = json.dumps({
        "timestamp": "2026-04-10T00:00:00Z",
        "layer": "L2",
        "event_type": "coder_run",
        "schema_version": 2,
        "session_id": "s1",
        "turn_id": "t1",
        "project_slug": "flat-app",
        "payload": {},
        "raw_ref": None,
    })
    obs = Observation.from_json(legacy)
    assert obs.sub_project is None
    assert obs.project_slug == "flat-app"


def test_roundtrip_with_sub_project_preserves_field():
    obs = Observation(
        timestamp="2026-04-20T00:00:00Z",
        layer=Layer.L2.value,
        event_type=EventType.BUILD_OUTCOME.value,
        project_slug="portfolio",
        sub_project="contact",
    )
    line = obs.to_jsonl()
    parsed = Observation.from_json(line)
    assert parsed.sub_project == "contact"
    assert parsed.project_slug == "portfolio"
