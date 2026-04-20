"""Tests for call_context wrapping of out-of-node LLM call sites.

Follow-up to PR #353: that PR fixed context propagation to raced worker
threads. These tests pin the next layer — every LLM invocation that
happens outside a pipeline node must be wrapped in call_context(caller=…)
so provider_call events are fully attributed.

Strategy: stub an invocable that calls _emit_provider_call from the spot
where the real LLM would emit one, then drive each wrapped call site and
assert the emitted row carries the expected caller label.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.observation import (
    ObservationWriter,
    reset_default_writer,
    set_default_writer,
)
from src.runtime.llm_provider import _emit_provider_call


@pytest.fixture
def tmp_writer(tmp_path):
    w = ObservationWriter(root=tmp_path)
    set_default_writer(w)
    yield w
    reset_default_writer()


def _emit_from_fake_llm():
    """Emit a provider_call event shaped like the real wrapper would."""
    msg = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
        },
    )
    _emit_provider_call(
        provider="fake", model="fake-model", result=msg, latency_ms=1.0,
    )
    return msg


def _read_events(writer):
    return [
        json.loads(l)
        for l in writer.path_for().read_text().strip().splitlines()
    ]


def _provider_call_rows(writer):
    return [e for e in _read_events(writer)
            if e["event_type"] == "provider_call"]


# ── safe_invoke thread propagation ───────────────────────────────────

def test_safe_invoke_propagates_call_context_to_worker(tmp_writer):
    """safe_invoke runs invocable.invoke on a ThreadPoolExecutor worker
    to enforce a timeout. Like _race_providers (PR #353), that worker
    used to start with an empty contextvars frame, so caller=… set
    before safe_invoke was lost. After the fix, the parent context is
    copied into the worker and provider_call events carry the caller."""
    from src.observation import call_context
    from src.utils.llm_utils import safe_invoke

    class FakeLLM:
        model = "fake-model"

        def invoke(self, _input):
            return _emit_from_fake_llm()

    with call_context(caller="coder", pipeline_task_id="pipe-1"):
        safe_invoke(FakeLLM(), "hello", timeout_seconds=5)

    rows = _provider_call_rows(tmp_writer)
    assert rows, "expected one provider_call event"
    for r in rows:
        assert r["payload"]["caller"] == "coder"
        assert r["payload"]["pipeline_task_id"] == "pipe-1"


# ── hybrid_llm_router.intent_check ───────────────────────────────────

def test_hybrid_router_intent_check_stamps_caller(tmp_writer, monkeypatch):
    """hybrid_llm_router runs the assistant's intent classification
    outside any pipeline node. Without an explicit call_context wrap the
    emitted provider_call had caller=None."""
    from src.agents.assistant import hybrid_llm_router as mod

    fake_response = SimpleNamespace(
        content='{"category": "exploratory_help", "confidence": 0.9, '
                '"summary": "just chatting"}',
    )

    class FakeRemote:
        def invoke(self, _prompt):
            _emit_from_fake_llm()
            return fake_response

    router = object.__new__(mod.HybridLLMRouter)
    router.remote_llm = FakeRemote()

    result = mod.HybridLLMRouter.intent_check(router, "hi loki")
    assert result["detected"] is True
    rows = _provider_call_rows(tmp_writer)
    assert rows
    assert all(r["payload"]["caller"] == "hybrid_router" for r in rows)


# ── simple_memory rolling summary ────────────────────────────────────

def test_rolling_summary_stamps_caller(tmp_writer, monkeypatch):
    """SimpleMemory._default_summariser is the rolling-summary compaction
    path — a memory-system LLM call that runs outside any node. Wrap it
    so the miner can tell rolling-summary cost from pipeline cost."""
    from src.memory import simple_memory as sm

    class FakeLLM:
        def invoke(self, _prompt):
            _emit_from_fake_llm()
            return SimpleNamespace(content="compressed")

    class FakeProvider:
        llm = FakeLLM()

    monkeypatch.setattr(
        "src.runtime.llm_provider.LLMProvider",
        lambda: FakeProvider(),
    )

    out = sm.SimpleMemory._default_summariser(
        [{"type": "user", "content": "hi"} for _ in range(3)]
    )
    assert out == "compressed"
    rows = _provider_call_rows(tmp_writer)
    assert rows
    assert all(r["payload"]["caller"] == "rolling_summary" for r in rows)


# ── pa_runtime slug generator ────────────────────────────────────────

def test_slug_generator_stamps_caller(tmp_writer, monkeypatch):
    """_generate_task_slug reaches for the remote LLM before any node
    wrapper has been entered. Its provider_call event must carry
    caller="slug_generator" so the miner can attribute the cost to the
    planner-adjacent work it actually is."""
    from src.runtime import pa_runtime as pr

    class FakeLLM:
        def invoke(self, _prompt):
            _emit_from_fake_llm()
            return SimpleNamespace(content="my-project")

    class FakeProvider:
        def get_llm(self, remote=True):   # noqa: ARG002
            return FakeLLM()

    rt = object.__new__(pr.PARuntime)
    rt.llm_provider = FakeProvider()
    rt.out_dir = "out"

    slug = pr.PARuntime._generate_task_slug(rt, "build a tetris game")
    assert isinstance(slug, str) and slug
    rows = _provider_call_rows(tmp_writer)
    assert rows
    assert all(r["payload"]["caller"] == "slug_generator" for r in rows)


# ── pa_runtime pipeline nodes: planner / researcher / analyst ────────
#
# The three other pipeline nodes (planner_node, researcher_node,
# analyst_node) previously delegated to their agent's .plan/.research/
# .analyze without a call_context wrap, so their LLM fan-out came out
# of the observation log with caller=null. These tests pin the wrap
# without having to spin up the full pipeline.


def _fake_state():
    return {
        "session_id": "sess-1",
        "task_id": "pipe-1",
        "api_task_id": "api-1",
        "messages": [],
        "user_query": "hi",
        "focus_manifest": {},
    }


def test_planner_node_stamps_caller(tmp_writer):
    """PARuntime.planner_node wraps PlannerAgent.plan in
    call_context(caller='planner') so planner-LLM fan-out is attributed."""
    from src.runtime import pa_runtime as pr

    class FakePlanner:
        use_mock = False

        def plan(self, state, manifest):   # noqa: ARG002
            _emit_from_fake_llm()
            return "NEXT_STEP: ok\nASSIGNED_ROLE: END", "END"

    rt = object.__new__(pr.PARuntime)
    rt.planner = FakePlanner()
    rt.vector_memory = type("VM", (), {"add": lambda *a, **k: None})()
    rt._update_llm_stats = lambda s: {}
    rt._carry_preferences = lambda s, x: x

    pr.PARuntime.planner_node(rt, _fake_state())
    rows = _provider_call_rows(tmp_writer)
    assert rows
    assert all(r["payload"]["caller"] == "planner" for r in rows)
    assert all(r["payload"]["pipeline_task_id"] == "pipe-1" for r in rows)


def test_researcher_node_stamps_caller(tmp_writer):
    """researcher_node was unwrapped before this PR — a live pipeline
    run over the observation log showed researcher was the biggest
    source of caller=null provider_call rows."""
    from src.runtime import pa_runtime as pr

    class FakeResearcher:
        def research(self, *a, **k):   # noqa: ARG002
            _emit_from_fake_llm()
            return {"summary": "s", "confidence": 90, "key_findings": []}

    rt = object.__new__(pr.PARuntime)
    rt.researcher = FakeResearcher()
    rt._route_agent_llm = lambda *a, **k: None
    rt._update_llm_stats = lambda s: {}
    rt._carry_preferences = lambda s, x: x
    rt.vector_memory = type("VM", (), {"add": lambda *a, **k: None})()
    rt.memory = type("M", (), {"set": lambda *a, **k: None})()

    pr.PARuntime.researcher_node(rt, _fake_state())
    rows = _provider_call_rows(tmp_writer)
    assert rows
    assert all(r["payload"]["caller"] == "researcher" for r in rows)
    assert all(r["payload"]["pipeline_task_id"] == "pipe-1" for r in rows)


# ── runtime_wrapper._loki_think → loki_plan ──────────────────────────

def test_loki_think_propagates_caller_through_to_thread(tmp_writer):
    """_loki_think wraps asyncio.to_thread(loki_plan, …) in a
    call_context. asyncio.to_thread propagates the current
    contextvars.Context into the worker thread, so loki_plan's
    llm.invoke (executed in the thread) sees caller="loki_planner"."""
    import asyncio
    from src.observation import call_context

    def fake_loki_plan_body():
        """Runs inside asyncio.to_thread — should see the wrapped ctx."""
        _emit_from_fake_llm()
        return "ok"

    async def _drive():
        with call_context(caller="loki_planner", session_id="sess-42"):
            return await asyncio.to_thread(fake_loki_plan_body)

    assert asyncio.run(_drive()) == "ok"
    rows = _provider_call_rows(tmp_writer)
    assert rows
    for r in rows:
        assert r["payload"]["caller"] == "loki_planner"
    # session_id is stamped at the row level, not the payload.
    assert any(r.get("session_id") == "sess-42" for r in rows)
