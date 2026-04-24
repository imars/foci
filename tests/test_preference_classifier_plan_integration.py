"""Integration: the preference classifier runs through ``plan()`` and
writes to the sidecar for the active project.

Mocks the LLM to return:
  1. A valid planner reply JSON on the first ``invoke``.
  2. A valid classifier JSON on the second ``invoke``.

After ``plan()`` returns, the sidecar under the active project should
hold the recognised reaction with the user's message as the reason.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


class _SequencedLLM:
    """Returns each of ``replies`` in order, then loops the last one.

    ``plan()`` calls ``llm.invoke`` once for the planner; the classifier
    calls ``safe_invoke(llm, ...)`` right after, which also hits
    ``llm.invoke``. Test needs two scripted returns.
    """

    def __init__(self, replies):
        self._replies = list(replies)
        self.call_count = 0

    def invoke(self, prompt, **kw):
        self.call_count += 1
        idx = min(self.call_count - 1, len(self._replies) - 1)
        text = self._replies[idx]

        class R:
            content = ""
            usage_metadata = {}

        R.content = text
        return R()


@pytest.fixture
def out_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "out"
    root.mkdir()
    # Stage a successful prior version so load_like's invalidation
    # doesn't drop the classifier-applied pin.
    (root / "equation-solver" / "v1").mkdir(parents=True)
    (root / "equation-solver" / "v1" / "equation-solver.html").write_text(
        "<html></html>")
    return root


def _planner_reply():
    """A valid LokiActionPlan JSON."""
    return json.dumps({
        "run_pipeline": False,
        "reply": "Acknowledged.",
        "assistant_reply": "Acknowledged.",
    })


def _classifier_reply_for_version_pin():
    return json.dumps({
        "class": "version_pin",
        "version": 1,
        "feature": None,
        "confidence": 0.95,
    })


def test_classifier_writes_pin_on_active_project(out_root, monkeypatch):
    from src.api.loki_planner import plan
    llm = _SequencedLLM([
        _planner_reply(),
        _classifier_reply_for_version_pin(),
    ])
    result = plan(
        user_prompt="v1 was better than what we have now",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=3,
        llm=llm,
        build_outcomes={"last_successful_slug": "equation-solver"},
    )
    # Planner response returned to caller.
    assert result is not None
    # The classifier ran and wrote the sidecar.
    from src.skills.likes import load_like
    like = load_like("equation-solver", out_root=str(out_root))
    assert like is not None
    assert like.base_version == "v1"
    # Reason is the raw message so the UI can show attribution.
    assert "v1 was better" in (like.reason or "")


def test_classifier_skipped_without_active_slug(out_root, monkeypatch):
    """No last_successful_slug → nothing to target, classifier skipped."""
    from src.api.loki_planner import plan
    llm = _SequencedLLM([_planner_reply(), "unused"])
    plan(
        user_prompt="v1 was better",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=3,
        llm=llm,
        build_outcomes={},
    )
    # Only the planner call happened; classifier was never reached.
    assert llm.call_count == 1
    assert not (out_root / "equation-solver" / ".likes.json").exists()


def test_classifier_skipped_by_prefilter_on_plain_chat(out_root):
    """A message with no preference keywords must not trigger an
    extra LLM call, even when a slug is active.
    """
    from src.api.loki_planner import plan
    llm = _SequencedLLM([_planner_reply(), "unused"])
    plan(
        user_prompt="what time is it?",
        conversation_history=[],
        notes=[],
        deferred=[],
        proactivity=3,
        llm=llm,
        build_outcomes={"last_successful_slug": "equation-solver"},
    )
    assert llm.call_count == 1
    assert not (out_root / "equation-solver" / ".likes.json").exists()
