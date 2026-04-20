"""call_context auto-stamping of project_slug / sub_project (follow-up to #370).

Context: PR #370 landed the multi-page M1 fan-out and added the
``sub_project`` field to ``Observation``, explicitly passing it at the
three L2 record() call sites in ``pa_runtime`` (architect_decomposition,
coder_run, tester_verdict). That covers events emitted from a node
that has ``state`` in hand, but not events emitted from the shared
``LLMWrapper`` — ``provider_call`` records sit behind a contextvar-
attributed boundary and can't see ``state``.

This change extends the existing ``call_context`` to carry the
sub-project slug (and project slug, symmetrically) and teaches
``record()`` to fall back to the context when a caller didn't pass
them explicitly. The multi-page orchestrator wraps each per-page
``run()`` in ``call_context(sub_project=page.slug)``, so every
``provider_call`` emitted deep in the LLM wrapper self-tags.

Tests pin:
- Explicit kwargs still win over the context (backward compatible).
- Context fallback fills in when kwargs are omitted.
- provider_call via `record()` directly gets stamped from context.
- Context restoration on exit / on exception (regression guard that
  ``call_context`` still cleans up after itself with the new fields).
"""
from __future__ import annotations

import json
import pytest

from src.observation import (
    EventType,
    Layer,
    ObservationWriter,
    record,
    reset_default_writer,
    set_default_writer,
)
from src.observation.call_context import call_context, get_call_context


@pytest.fixture
def tmp_writer(tmp_path):
    w = ObservationWriter(root=tmp_path)
    set_default_writer(w)
    yield w
    reset_default_writer()


def _read_events(writer: ObservationWriter):
    path = writer.path_for()
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ── Auto-stamping ────────────────────────────────────────────────────────


def test_record_picks_sub_project_from_call_context(tmp_writer):
    """The hot path for LLMWrapper: provider_call is emitted from a
    site with no `state` in scope. The orchestrator wraps the per-page
    run() in call_context(sub_project=...); deep record() calls must
    pull the slug without explicit plumbing."""
    with call_context(sub_project="about"):
        record(
            Layer.L2, EventType.PROVIDER_CALL,
            session_id="s1", turn_id="t1",
            payload={"provider": "cerebras", "input_tokens": 10},
        )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["sub_project"] == "about"


def test_record_picks_project_slug_from_call_context(tmp_writer):
    """Symmetry: project_slug auto-stamps from context too. Same
    motivation — LLMWrapper doesn't see `state.task_slug` either."""
    with call_context(project_slug="portfolio"):
        record(
            Layer.L2, EventType.PROVIDER_CALL,
            session_id="s1", turn_id="t1",
            payload={},
        )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["project_slug"] == "portfolio"


def test_record_picks_both_from_call_context(tmp_writer):
    with call_context(project_slug="portfolio", sub_project="home"):
        record(
            Layer.L2, EventType.PROVIDER_CALL,
            session_id="s1", turn_id="t1",
            payload={},
        )
    events = _read_events(tmp_writer)
    assert len(events) == 1
    assert events[0]["project_slug"] == "portfolio"
    assert events[0]["sub_project"] == "home"


# ── Explicit-wins-over-context (back-compat) ─────────────────────────────


def test_explicit_sub_project_wins_over_context(tmp_writer):
    """The three L2 pa_runtime call sites pass sub_project explicitly.
    Their value must still win even when a context is active — the
    orchestrator's per-run context is a *default*, not an override."""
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


def test_explicit_project_slug_wins_over_context(tmp_writer):
    with call_context(project_slug="other"):
        record(
            Layer.L2, EventType.CODER_RUN,
            session_id="s1", turn_id="t1",
            project_slug="portfolio",
            payload={},
        )
    events = _read_events(tmp_writer)
    assert events[0]["project_slug"] == "portfolio"


def test_no_context_no_kwargs_writes_null(tmp_writer):
    """Regression guard: outside any call_context, a record() call
    without the kwargs still writes null (not an inherited value from
    some stale contextvar)."""
    record(
        Layer.L1, EventType.USER_UTTERANCE,
        session_id="s1", turn_id="t1",
        payload={},
    )
    events = _read_events(tmp_writer)
    assert events[0]["project_slug"] is None
    assert events[0]["sub_project"] is None


# ── Context lifecycle (regression guard for the new fields) ──────────────


def test_context_restores_sub_project_on_exit():
    assert "sub_project" not in get_call_context()
    with call_context(sub_project="home"):
        assert get_call_context()["sub_project"] == "home"
    assert "sub_project" not in get_call_context()


def test_context_restores_on_exception():
    assert "sub_project" not in get_call_context()
    with pytest.raises(RuntimeError):
        with call_context(sub_project="home", project_slug="portfolio"):
            raise RuntimeError("boom")
    assert "sub_project" not in get_call_context()
    assert "project_slug" not in get_call_context()


def test_nested_context_inner_overrides_outer_sub_project():
    with call_context(sub_project="home", project_slug="portfolio"):
        assert get_call_context()["sub_project"] == "home"
        with call_context(sub_project="about"):
            ctx = get_call_context()
            # project_slug inherited from outer, sub_project overridden.
            assert ctx["project_slug"] == "portfolio"
            assert ctx["sub_project"] == "about"
        # Inner popped; outer visible again.
        assert get_call_context()["sub_project"] == "home"


def test_outer_context_does_not_leak_into_sibling(tmp_writer):
    """Two sibling per-page runs inside the same outer run must not
    bleed their sub_project into each other. This is the core
    invariant the fan-out orchestrator relies on."""
    with call_context(project_slug="portfolio"):
        with call_context(sub_project="home"):
            record(
                Layer.L2, EventType.PROVIDER_CALL,
                session_id="s1", turn_id="t1",
                payload={},
            )
        with call_context(sub_project="about"):
            record(
                Layer.L2, EventType.PROVIDER_CALL,
                session_id="s1", turn_id="t1",
                payload={},
            )
    events = _read_events(tmp_writer)
    assert len(events) == 2
    assert events[0]["sub_project"] == "home"
    assert events[1]["sub_project"] == "about"
    assert all(e["project_slug"] == "portfolio" for e in events)
