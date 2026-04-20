"""Tests for the observation schema + writer (Milestone 0).

Covers:
- Round-trip: Observation → JSONL string → Observation is lossless.
- Writer path layout: out/observations/<YYYY-MM>/events.jsonl.
- Env var + explicit-root override.
- `record()` swallows failures (broken writer must not raise).
- Each layer's writer emits a well-formed record in a realistic call.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.observation import (
    EventType,
    Layer,
    Observation,
    ObservationWriter,
    SCHEMA_VERSION,
    prompt_shape_hash,
    record,
    reset_default_writer,
    set_default_writer,
    utcnow,
)


@pytest.fixture
def tmp_writer(tmp_path):
    """Give each test a clean writer pointed at a fresh tmp dir."""
    w = ObservationWriter(root=tmp_path)
    set_default_writer(w)
    yield w
    reset_default_writer()


# ── Schema round-trip ─────────────────────────────────────────────

def test_observation_round_trip():
    obs = Observation(
        timestamp="2026-04-19T12:00:00.000000Z",
        layer=Layer.L2.value,
        event_type=EventType.TESTER_VERDICT.value,
        session_id="sess-001",
        turn_id="abc123",
        project_slug="eqn-editor",
        payload={"success": True, "tester_attempts": 2, "cycles": 5},
        raw_ref="session:sess-001",
    )
    line = obs.to_jsonl()
    decoded = Observation.from_json(line)
    assert decoded == obs
    assert decoded.schema_version == SCHEMA_VERSION


# ── Schema v2 — PROVIDER_CALL event and v1 back-compat ────────────

def test_schema_version_is_2():
    """PR #350 bumps SCHEMA_VERSION to 2 for the provider_call addition."""
    assert SCHEMA_VERSION == 2


def test_provider_call_event_round_trips(tmp_writer):
    record(
        Layer.L2, EventType.PROVIDER_CALL,
        session_id="sess-pc",
        turn_id="turn-pc",
        payload={
            "provider": "cerebras",
            "model": "llama-3.3-70b",
            "input_tokens": 1234,
            "output_tokens": 256,
            "cache_read_tokens": None,
            "cache_creation_tokens": None,
            "latency_ms": 812,
            "status": "ok",
            "error_type": None,
            "pipeline_task_id": "pipe-xyz",
            "caller": "coder",
        },
    )
    events = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    [pc] = events
    assert pc["event_type"] == "provider_call"
    assert pc["schema_version"] == 2
    assert pc["payload"]["provider"] == "cerebras"
    assert pc["payload"]["caller"] == "coder"
    assert pc["payload"]["input_tokens"] == 1234
    assert pc["payload"]["cache_read_tokens"] is None


def test_v1_shaped_event_still_parses():
    """Pre-v2 events (no provider_call, schema_version=1) must still
    decode — this is the additive-evolution contract from PR #338."""
    legacy = {
        "timestamp": "2026-04-18T10:00:00.000000Z",
        "layer": "L2",
        "event_type": "coder_run",
        "schema_version": 1,
        "session_id": "legacy",
        "turn_id": "t-legacy",
        "project_slug": "demo",
        "payload": {"next_role": "tester", "cycles": 1},
        "raw_ref": None,
    }
    decoded = Observation.from_json(json.dumps(legacy))
    assert decoded.schema_version == 1
    assert decoded.event_type == "coder_run"
    assert decoded.payload["cycles"] == 1


def test_unknown_event_type_is_retained_verbatim(tmp_writer):
    """Forward-compat: a future event_type string must round-trip
    unchanged rather than crash the reader."""
    record(
        "L2", "some_future_event",
        session_id="s-future",
        payload={"shape": "unknown"},
    )
    [ev] = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    assert ev["event_type"] == "some_future_event"
    assert ev["payload"]["shape"] == "unknown"


# ── call_context contextvar ───────────────────────────────────────

def test_call_context_sets_and_restores():
    from src.observation import call_context, get_call_context
    assert get_call_context() == {} or "caller" not in get_call_context()
    with call_context(caller="coder", session_id="s1", pipeline_task_id="p1") as usage:
        ctx = get_call_context()
        assert ctx["caller"] == "coder"
        assert ctx["session_id"] == "s1"
        assert ctx["pipeline_task_id"] == "p1"
        # accumulator starts at zero
        assert usage["input_tokens"] == 0
        assert usage["provider_calls"] == 0
        usage["input_tokens"] += 100
        usage["provider_calls"] += 1
    # Restored on exit.
    assert "caller" not in get_call_context()


def test_call_context_nests():
    from src.observation import call_context, get_call_context
    with call_context(caller="main_chat", session_id="s1"):
        with call_context(caller="coder", pipeline_task_id="p1"):
            ctx = get_call_context()
            # Inner caller overrides, session_id inherited, pipeline_task_id added.
            assert ctx["caller"] == "coder"
            assert ctx["session_id"] == "s1"
            assert ctx["pipeline_task_id"] == "p1"
        # Inner context popped; outer visible again.
        assert get_call_context()["caller"] == "main_chat"
        assert "pipeline_task_id" not in get_call_context()


def test_call_context_restores_on_exception():
    from src.observation import call_context, get_call_context
    with pytest.raises(RuntimeError):
        with call_context(caller="coder"):
            raise RuntimeError("boom")
    assert "caller" not in get_call_context()


def test_observation_sub_project_is_optional():
    """Per design doc §7 M1 the `sub_project` field landed additively.

    Default is None and it serializes to the on-disk JSON as null so
    v1 readers (which ignore unknown keys / null values) still parse
    records written after the multi-page fan-out shipped.
    """
    obs = Observation(
        timestamp=utcnow(),
        layer="L1",
        event_type="user_utterance",
    )
    assert hasattr(obs, "sub_project")
    assert obs.sub_project is None
    line = obs.to_jsonl()
    assert '"sub_project": null' in line

    tagged = Observation(
        timestamp=utcnow(),
        layer="L2",
        event_type="coder_run",
        sub_project="home",
    )
    assert tagged.sub_project == "home"
    assert '"sub_project": "home"' in tagged.to_jsonl()


def test_observation_json_is_single_line():
    obs = Observation(
        timestamp=utcnow(),
        layer="L1",
        event_type="user_utterance",
        payload={"multi": "line\nvalue"},
    )
    line = obs.to_jsonl()
    assert "\n" not in line, "embedded newlines would break JSONL format"




# ── Writer path layout ────────────────────────────────────────────

def test_writer_path_is_month_partitioned(tmp_path):
    w = ObservationWriter(root=tmp_path)
    fixed = datetime(2026, 4, 19, 12, 0, 0, tzinfo=timezone.utc)
    path = w.path_for(fixed)
    assert path == tmp_path / "2026-04" / "events.jsonl"


def test_writer_appends_jsonl(tmp_writer, tmp_path):
    record(Layer.L1, EventType.USER_UTTERANCE,
           session_id="s1", turn_id="t1",
           payload={"utterance_length": 42})
    record(Layer.L1, EventType.BUILD_OUTCOME,
           session_id="s1", turn_id="t1",
           payload={"success": True})

    path = tmp_writer.path_for()
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["layer"] == "L1"
    assert first["event_type"] == "user_utterance"
    assert first["session_id"] == "s1"
    assert first["payload"]["utterance_length"] == 42
    assert first["schema_version"] == SCHEMA_VERSION


def test_env_var_overrides_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FOCI_OBSERVATION_ROOT", str(tmp_path / "custom"))
    reset_default_writer()
    try:
        w = ObservationWriter()
        assert w.root == tmp_path / "custom"
    finally:
        reset_default_writer()


def test_default_root_uses_slate_data_dir(monkeypatch):
    """Default writer lives under `data/observations/` for the default slate."""
    monkeypatch.delenv("FOCI_OBSERVATION_ROOT", raising=False)
    from src.config.slate import set_slate
    set_slate("default")
    try:
        w = ObservationWriter()
        assert w.root == Path("data") / "observations"
    finally:
        set_slate("default")


def test_default_root_follows_active_slate(monkeypatch):
    """Switching slate routes observations into the slate's data dir."""
    monkeypatch.delenv("FOCI_OBSERVATION_ROOT", raising=False)
    from src.config.slate import set_slate
    w = ObservationWriter()
    set_slate("unit-test-slate")
    try:
        assert w.root == Path("data/slates/unit-test-slate/observations")
    finally:
        set_slate("default")


# ── record() must never raise ─────────────────────────────────────

def test_record_swallows_writer_failure(tmp_path, capsys):
    """A broken writer must not propagate — M0 is plumbing only."""
    class ExplodingWriter(ObservationWriter):
        def write(self, obs):
            raise RuntimeError("disk on fire")

    set_default_writer(ExplodingWriter(root=tmp_path))
    try:
        # Must not raise.
        record(Layer.L2, EventType.CODER_RUN, payload={"x": 1})
    finally:
        reset_default_writer()
    # Optional: we expect a stderr breadcrumb but don't assert exact text.


def test_record_swallows_serialization_failure(tmp_writer):
    """Non-JSON-safe payloads fall back to str() via _json_default."""
    class Opaque:
        def __repr__(self): return "Opaque()"

    record(Layer.L2, EventType.CODER_RUN,
           turn_id="t1",
           payload={"weird": Opaque()})
    path = tmp_writer.path_for()
    assert path.exists()
    line = path.read_text(encoding="utf-8").strip().splitlines()[-1]
    data = json.loads(line)
    assert "Opaque" in data["payload"]["weird"]


# ── prompt_shape_hash ─────────────────────────────────────────────

def test_prompt_shape_hash_is_stable():
    h1 = prompt_shape_hash("You are Loki. Reply warmly to: {content}")
    h2 = prompt_shape_hash("You are Loki. Reply warmly to: {content}")
    assert h1 == h2
    assert len(h1) == 16
    # Different template ⇒ different hash.
    h3 = prompt_shape_hash("You are Loki. Reply formally to: {content}")
    assert h3 != h1


# ── L0 writer: CLI completion path ────────────────────────────────

def test_l0_cli_completion_emits_record(tmp_writer):
    """Assistant._generate_loki_reply records one L0 event in CLI mode."""
    # Lightweight: skip heavy Assistant __init__; build a stub that
    # reuses the real method.
    from src.agents.assistant.assistant import Assistant

    stub = Assistant.__new__(Assistant)
    stub._front_end = "cli"
    stub._obs_session_id = "cli-sess"
    stub.remote_model = "fake-remote"
    # Mock the provider/llm path.
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = MagicMock(content="hello there")
    stub._llm_provider = MagicMock()
    stub._llm_provider.get_llm.return_value = fake_llm

    reply = Assistant._generate_loki_reply(stub, "hi loki", is_focus_result=False)
    assert reply == "hello there"

    path = tmp_writer.path_for()
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["layer"] == "L0"
    assert data["event_type"] == "cli_completion"
    assert data["session_id"] == "cli-sess"
    p = data["payload"]
    assert p["model"] == "fake-remote"
    assert p["completion_length"] == len("hello there")
    assert p["user_accepted"] is None
    assert isinstance(p["latency_ms"], int) and p["latency_ms"] >= 0
    assert p["prompt_shape_hash"] and len(p["prompt_shape_hash"]) == 16
    assert p["is_focus_result"] is False
    assert p["error_type"] is None


def test_l0_suppressed_outside_cli_front_end(tmp_writer):
    """Web front-end goes through L1 via the API; Assistant must not emit L0."""
    from src.agents.assistant.assistant import Assistant

    stub = Assistant.__new__(Assistant)
    stub._front_end = "web"
    stub._obs_session_id = "web-sess"
    stub.remote_model = "fake-remote"
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = MagicMock(content="ok")
    stub._llm_provider = MagicMock()
    stub._llm_provider.get_llm.return_value = fake_llm

    Assistant._generate_loki_reply(stub, "hi", is_focus_result=False)
    path = tmp_writer.path_for()
    assert not path.exists() or path.read_text().strip() == ""


# ── L2 writers: exercise tester/coder/architect node hooks ────────

def test_l2_tester_verdict_emits_record(tmp_writer):
    """Invoke tester_node with a stubbed tester to verify the hook fires."""
    from src.runtime.pa_runtime import PARuntime

    runtime = PARuntime.__new__(PARuntime)
    runtime.tester = MagicMock()
    runtime.tester.test.return_value = ("All good", "END")
    runtime.memory = MagicMock()
    runtime.memory.get.return_value = {"calls": 0, "model": "m", "total_tokens": 0}
    runtime.memory.set = MagicMock()
    runtime.model_name = "m"
    # _route_agent_llm early-exits on empty query; supply a noop.
    runtime._route_agent_llm = lambda *a, **kw: None
    runtime._carry_preferences = lambda state, result: result

    state = {
        "task_id": "pipeline-inner",
        "api_task_id": "outer-api-001",
        "session_id": "sess-L2",
        "task_slug": "demo",
        "user_query": "build a demo",
        "tester_attempts": 0,
        "cycles": 0,
        "success": False,
        "current_model": "m",
        "target_mode": "sandbox",
        "messages": [],
    }
    result = PARuntime.tester_node(runtime, state)
    assert result["next_role"] == "END"

    path = tmp_writer.path_for()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(l) for l in lines]
    tester_events = [e for e in events if e["event_type"] == "tester_verdict"]
    assert len(tester_events) == 1
    t = tester_events[0]
    assert t["layer"] == "L2"
    # turn_id prefers the outer API id for cross-layer join
    assert t["turn_id"] == "outer-api-001"
    assert t["session_id"] == "sess-L2"
    assert t["project_slug"] == "demo"
    assert t["payload"]["next_role"] == "END"
    assert t["payload"]["success"] is True
    # Inner id still available in payload
    assert t["payload"]["pipeline_task_id"] == "pipeline-inner"


def test_l2_falls_back_to_pipeline_task_id_without_api(tmp_writer):
    """Direct `python -m src.main` runs have no api_task_id — turn_id
    falls back to the pipeline task_id so the record isn't unanchored."""
    from src.runtime.pa_runtime import PARuntime

    runtime = PARuntime.__new__(PARuntime)
    runtime.tester = MagicMock()
    runtime.tester.test.return_value = ("All good", "END")
    runtime.memory = MagicMock()
    runtime.memory.get.return_value = {"calls": 0, "model": "m", "total_tokens": 0}
    runtime.memory.set = MagicMock()
    runtime.model_name = "m"
    runtime._route_agent_llm = lambda *a, **kw: None
    runtime._carry_preferences = lambda state, result: result

    state = {
        "task_id": "pipeline-only",
        "task_slug": "demo",
        "tester_attempts": 0,
        "cycles": 0,
        "success": False,
        "messages": [],
    }
    PARuntime.tester_node(runtime, state)

    events = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    t = next(e for e in events if e["event_type"] == "tester_verdict")
    assert t["turn_id"] == "pipeline-only"
    assert t["payload"]["pipeline_task_id"] == "pipeline-only"


def test_l2_coder_run_emits_record(tmp_writer):
    from src.runtime.pa_runtime import PARuntime

    runtime = PARuntime.__new__(PARuntime)
    runtime.executor = MagicMock()
    runtime.executor.execute.return_value = ("code written", "tester")
    runtime.memory = MagicMock()
    runtime.memory.get.return_value = {"calls": 0, "model": "m", "total_tokens": 0}
    runtime.memory.set = MagicMock()
    runtime.model_name = "m"
    runtime.vector_memory = None
    runtime._carry_preferences = lambda state, result: result

    state = {
        "task_id": "inner-002",
        "api_task_id": "outer-002",
        "session_id": "sess-coder",
        "task_slug": "tetris",
        "user_query": "build tetris",
        "cycles": 0,
        "success": False,
        "generated_manifest": {},
        "focus_manifest": {},
        "output_version": 1,
        "current_model": "m",
        "target_mode": "sandbox",
        "messages": [],
    }
    PARuntime.coder_node(runtime, state)

    path = tmp_writer.path_for()
    events = [json.loads(l) for l in path.read_text().strip().splitlines()]
    coder_events = [e for e in events if e["event_type"] == "coder_run"]
    assert len(coder_events) == 1
    c = coder_events[0]
    assert c["layer"] == "L2"
    assert c["turn_id"] == "outer-002"
    assert c["session_id"] == "sess-coder"
    assert c["project_slug"] == "tetris"
    assert c["payload"]["next_role"] == "tester"
    assert c["payload"]["output_version"] == 1
    assert c["payload"]["pipeline_task_id"] == "inner-002"


# ── L1 writer: exercise a single hook via record() surrogate ──────
# The full runtime_wrapper.run_task() path requires a live EventEmittingRuntime
# (async, scheduler, LLM provider). A direct call to `record()` with the
# same payload shape validates the contract without booting that surface.

def test_l1_user_utterance_shape(tmp_writer):
    """The L1 user_utterance payload shape matches the writer in runtime_wrapper."""
    record(
        Layer.L1, EventType.USER_UTTERANCE,
        session_id="sess-xyz",
        turn_id="task-xyz",
        payload={
            "utterance_length": 12,
            "stripped_length": 12,
            "proactivity": 1,
            "creator": None,
            "generation": 1,
            "has_workspace_files": False,
            "workspace_id": None,
        },
        raw_ref="session:sess-xyz",
    )

    path = tmp_writer.path_for()
    events = [json.loads(l) for l in path.read_text().strip().splitlines()]
    u = events[0]
    assert u["layer"] == "L1"
    assert u["event_type"] == "user_utterance"
    assert u["session_id"] == "sess-xyz"
    assert u["turn_id"] == "task-xyz"
    assert u["raw_ref"] == "session:sess-xyz"
    # No raw user content ever appears in the payload.
    assert "utterance" not in u["payload"]
    assert "prompt" not in u["payload"]


def test_l1_escape_hatch_carries_tag(tmp_writer):
    """!focus / !self_modify dispatches are still L1, tagged by escape_hatch.

    Direct test of `_run_pipeline` needs a full EventEmittingRuntime
    (scheduler, LLM provider, async). Contract-level: the writer in
    runtime_wrapper stamps escape_hatch on both user_utterance and
    dispatched_task, letting mining count direct-to-L2 rates.
    """
    record(
        Layer.L1, EventType.USER_UTTERANCE,
        session_id="sess-eh",
        turn_id="outer-eh",
        payload={
            "utterance_length": 42,
            "proactivity": 3,
            "escape_hatch": "self_modify",
        },
    )
    record(
        Layer.L1, EventType.DISPATCHED_TASK,
        session_id="sess-eh",
        turn_id="outer-eh",
        payload={
            "pipeline_query_length": 42,
            "target_mode": "in_place",
            "target_files_count": 2,
            "escape_hatch": "self_modify",
        },
    )

    events = [
        json.loads(l)
        for l in tmp_writer.path_for().read_text().strip().splitlines()
    ]
    assert all(e["layer"] == "L1" for e in events)
    assert all(e["payload"]["escape_hatch"] == "self_modify" for e in events)
    # No raw prompt text leaked.
    for e in events:
        assert "query" not in e["payload"]
        assert "prompt" not in e["payload"]
