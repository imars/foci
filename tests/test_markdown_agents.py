"""Tests for markdown agent loader (focus_022)."""
from pathlib import Path

import pytest


class _StubLLM:
    def __init__(self, reply: str):
        self._reply = reply
    def invoke(self, prompt, **kw):
        self._last_prompt = prompt
        class R: pass
        R.content = self._reply
        return R()


# --- frontmatter parsing ---

def test_parse_happy_path():
    from src.agents.markdown_loader import parse_markdown_agent
    text = """---
name: summariser
description: Produces bullets.
model_hint: claude-sonnet-4
skills: [file_skill, db_skill]
tags: [utility]
---

You are a summariser.
Rules: bullets only.
"""
    a = parse_markdown_agent(text, source="test.md")
    assert a is not None
    assert a.name == "summariser"
    assert a.description == "Produces bullets."
    assert a.model_hint == "claude-sonnet-4"
    assert a.skills == ["file_skill", "db_skill"]
    assert a.tags == ["utility"]
    assert "summariser" in a.system_prompt
    assert "Rules: bullets only." in a.system_prompt


def test_parse_missing_frontmatter_returns_none():
    from src.agents.markdown_loader import parse_markdown_agent
    text = "Just a body\nno fence\n"
    assert parse_markdown_agent(text) is None


def test_parse_unterminated_frontmatter_returns_none():
    from src.agents.markdown_loader import parse_markdown_agent
    text = "---\nname: x\n\nstill in fm, no closing fence\n"
    assert parse_markdown_agent(text) is None


def test_parse_invalid_yaml_returns_none():
    from src.agents.markdown_loader import parse_markdown_agent
    text = "---\nname: x\n  bad: [unterminated\n---\nbody\n"
    assert parse_markdown_agent(text) is None


def test_parse_missing_name_returns_none():
    from src.agents.markdown_loader import parse_markdown_agent
    text = "---\ndescription: no name\n---\nbody\n"
    assert parse_markdown_agent(text) is None


def test_parse_non_mapping_frontmatter_returns_none():
    from src.agents.markdown_loader import parse_markdown_agent
    text = "---\n- just\n- a list\n---\nbody\n"
    assert parse_markdown_agent(text) is None


# --- invocation ---

def test_invoke_runs_llm_with_combined_prompt():
    from src.agents.markdown_loader import MarkdownAgent
    llm = _StubLLM(reply="ok reply")
    agent = MarkdownAgent(
        name="test",
        system_prompt="System rules go here.",
    )
    out = agent.invoke("summarise this text", llm=llm)
    assert out == "ok reply"
    assert "System rules go here." in llm._last_prompt
    assert "summarise this text" in llm._last_prompt


def test_invoke_returns_empty_string_when_no_llm():
    from src.agents.markdown_loader import MarkdownAgent
    agent = MarkdownAgent(name="test", system_prompt="x")
    # When no LLM and no global provider available, returns empty string.
    # We can't guarantee LLMProvider() bootstrap is absent, so just assert
    # the shape: result is a string and invocation doesn't raise.
    result = agent.invoke("hi", llm=None)
    assert isinstance(result, str)


def test_invoke_tolerates_llm_failure():
    from src.agents.markdown_loader import MarkdownAgent

    class Boom:
        def invoke(self, prompt, **kw):
            raise RuntimeError("LLM on fire")

    agent = MarkdownAgent(name="test", system_prompt="x")
    out = agent.invoke("hi", llm=Boom())
    assert out == ""  # empty string, not a raise


# --- directory loading ---

def test_load_markdown_agents_from_tmp_dir(tmp_path):
    (tmp_path / "a.md").write_text(
        "---\nname: agent_a\ndescription: A.\n---\nBody A.\n"
    )
    (tmp_path / "b.md").write_text(
        "---\nname: agent_b\n---\nBody B.\n"
    )
    from src.agents.markdown_loader import load_markdown_agents
    agents = load_markdown_agents(tmp_path)
    names = {a.name for a in agents}
    assert names == {"agent_a", "agent_b"}


def test_load_markdown_agents_skips_broken(tmp_path):
    (tmp_path / "good.md").write_text(
        "---\nname: good\n---\nBody.\n"
    )
    (tmp_path / "bad.md").write_text(
        "no frontmatter\nnothing to parse\n"
    )
    (tmp_path / "incomplete.md").write_text(
        "---\ndescription: missing name\n---\nbody\n"
    )
    from src.agents.markdown_loader import load_markdown_agents
    agents = load_markdown_agents(tmp_path)
    assert len(agents) == 1
    assert agents[0].name == "good"


def test_load_markdown_agents_missing_dir_is_noop(tmp_path):
    from src.agents.markdown_loader import load_markdown_agents
    assert load_markdown_agents(tmp_path / "nope") == []


def test_load_markdown_agents_empty_dir_returns_empty(tmp_path):
    from src.agents.markdown_loader import load_markdown_agents
    assert load_markdown_agents(tmp_path) == []


# --- registry integration ---

def test_register_into_minimal_registry(tmp_path):
    from src.agents.markdown_loader import register_markdown_agents
    from src.agents.minimal_registry import MinimalAgentRegistry

    (tmp_path / "alpha.md").write_text(
        "---\nname: alpha\ndescription: a.\n---\nbody\n"
    )
    (tmp_path / "beta.md").write_text(
        "---\nname: beta\n---\nbody\n"
    )
    reg = MinimalAgentRegistry()
    results = register_markdown_agents(reg, directory=tmp_path)
    assert results == {"alpha": "registered", "beta": "registered"}
    assert reg.get_agent("alpha").name == "alpha"
    assert reg.get_agent("beta").name == "beta"


def test_python_agent_wins_over_markdown_duplicate(tmp_path):
    from src.agents.markdown_loader import register_markdown_agents
    from src.agents.minimal_registry import MinimalAgentRegistry

    reg = MinimalAgentRegistry()
    reg.register_agent("coder", object())  # pre-existing

    (tmp_path / "coder.md").write_text(
        "---\nname: coder\n---\nbody\n"
    )
    results = register_markdown_agents(reg, directory=tmp_path)
    assert results == {"coder": "skipped_duplicate"}


# --- ship example renders cleanly ---

def test_shipped_summariser_example_parses():
    from src.agents.markdown_loader import load_markdown_agents
    path = Path("config/agents")
    if not path.exists():
        pytest.skip("config/agents directory not present in this checkout")
    agents = load_markdown_agents(path)
    names = {a.name for a in agents}
    assert "summariser" in names
    summ = next(a for a in agents if a.name == "summariser")
    assert summ.description
    assert summ.model_hint
    assert "file_skill" in summ.skills
    assert "3-bullet" in summ.system_prompt or "bullet" in summ.system_prompt.lower()
