"""Tests for Analyst auto-chip proposal (focus_015 increment 3)."""
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    from src.memory import session_store as ss_mod
    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None
    yield ss_mod.SessionStore()
    ss_mod._store_instance = None
    ss_mod.SessionStore._instance = None


def _analyst_with_bus():
    from src.agents.analyst import AnalystAgent
    return AnalystAgent(signal_bus=MagicMock(), llm=None)


def test_propose_chips_is_noop_below_proactivity_two(fresh_store, monkeypatch):
    s = fresh_store.create(title="main")
    a = _analyst_with_bus()
    # Even with warnings available, low proactivity → no proposals.
    assert a.propose_chips(s["id"], proactivity=1) == []
    assert a.propose_chips(s["id"], proactivity=0) == []
    assert fresh_store.list_chips(s["id"]) == []


def test_propose_chips_is_noop_for_missing_session():
    a = _analyst_with_bus()
    assert a.propose_chips("no-such-session", proactivity=3) == []


def test_pattern_1_knowledge_warning_becomes_chip(fresh_store, monkeypatch):
    """A single validator warning surfaces as a chip with file:line tldr."""
    from src.agents import analyst as analyst_mod
    from src.runtime.knowledge import KnowledgeWarning

    fake_warn = KnowledgeWarning(
        file="config/knowledge/test.yaml",
        line=42,
        field="build_steps.thing[0].diff_hint",
        message="unknown diff_hint 'py'",
    )
    monkeypatch.setattr(
        "src.runtime.knowledge.validate_knowledge_files",
        lambda: [fake_warn],
    )
    # Stop signal-bus / reflection noise from also proposing chips.
    monkeypatch.setattr("src.reflection.engine.analyze", lambda: [])

    s = fresh_store.create(title="main")
    a = _analyst_with_bus()
    a.signal_bus.get_signals = MagicMock(return_value=[])

    proposed = a.propose_chips(s["id"], proactivity=2)
    assert len(proposed) == 1
    chip = proposed[0]
    assert "test.yaml" in chip["title"]
    assert "config/knowledge/test.yaml:42" in chip["tldr"]
    assert chip["status"] == "pending"


def test_pattern_2_systemic_signal_burst_becomes_chip(fresh_store, monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr(
        "src.runtime.knowledge.validate_knowledge_files",
        lambda: [],
    )
    monkeypatch.setattr("src.reflection.engine.analyze", lambda: [])

    def sig(sev, agent, title):
        m = MagicMock()
        m.severity = sev
        m.source_agent = agent
        m.title = title
        m.timestamp = 0
        m.is_systemic.return_value = True
        return m

    s = fresh_store.create()
    a = _analyst_with_bus()
    a.signal_bus.get_signals = MagicMock(return_value=[
        sig("high", "coder", "tool failure A"),
        sig("high", "coder", "tool failure B"),
        sig("critical", "tester", "assertion miss"),
    ])

    proposed = a.propose_chips(s["id"], proactivity=2)
    assert len(proposed) == 1
    assert "systemic signals" in proposed[0]["title"].lower()


def test_pattern_3_reflection_high_effort_becomes_chip(fresh_store, monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr(
        "src.runtime.knowledge.validate_knowledge_files",
        lambda: [],
    )

    reflection = MagicMock()
    reflection.category = "high_effort"
    reflection.evidence = "pdf tasks avg 4.2 tester iterations"
    reflection.suggestion = "consider adding pdf_page_break knowledge hint"
    monkeypatch.setattr("src.reflection.engine.analyze",
                        lambda: [reflection])

    s = fresh_store.create()
    a = _analyst_with_bus()
    a.signal_bus.get_signals = MagicMock(return_value=[])

    proposed = a.propose_chips(s["id"], proactivity=2)
    assert len(proposed) == 1
    assert "high_effort" in proposed[0]["title"]
    # tldr prefers suggestion; evidence flows into the prompt.
    assert "pdf_page_break" in proposed[0]["tldr"]
    assert "pdf tasks" in proposed[0]["prompt"]


def test_propose_chips_is_idempotent(fresh_store, monkeypatch):
    """Running the proposer twice must not pile up duplicate chips."""
    from src.agents import analyst as analyst_mod
    from src.runtime.knowledge import KnowledgeWarning

    warn = KnowledgeWarning(
        file="config/knowledge/a.yaml", line=1, field="name",
        message="missing",
    )
    monkeypatch.setattr(
        "src.runtime.knowledge.validate_knowledge_files", lambda: [warn])
    monkeypatch.setattr("src.reflection.engine.analyze", lambda: [])

    s = fresh_store.create()
    a = _analyst_with_bus()
    a.signal_bus.get_signals = MagicMock(return_value=[])

    first = a.propose_chips(s["id"], proactivity=2)
    second = a.propose_chips(s["id"], proactivity=2)
    assert len(first) == 1
    assert len(second) == 0
    assert len(fresh_store.list_chips(s["id"])) == 1


def test_proposer_never_auto_accepts(fresh_store, monkeypatch):
    """Safety constraint: advisory only — chip must stay pending."""
    from src.runtime.knowledge import KnowledgeWarning

    monkeypatch.setattr(
        "src.runtime.knowledge.validate_knowledge_files",
        lambda: [KnowledgeWarning(file="x.yaml", line=1, field="name",
                                    message="missing")])
    monkeypatch.setattr("src.reflection.engine.analyze", lambda: [])

    s = fresh_store.create()
    a = _analyst_with_bus()
    a.signal_bus.get_signals = MagicMock(return_value=[])

    proposed = a.propose_chips(s["id"], proactivity=3)
    assert len(proposed) == 1
    assert proposed[0]["status"] == "pending"
    # Nothing should have transitioned to accepted or executed.
    assert proposed[0]["accepted_branch"] is None
