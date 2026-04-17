"""Tests for PARuntime markdown-agent auto-registration (focus_024 inc.2)."""
import pytest


def _mock_runtime_init_deps(monkeypatch):
    """Stub out the LLM / Chroma / signal-bus / agent-factory chain so
    PARuntime.__init__ can run offline in a test environment."""
    from unittest.mock import MagicMock

    # Replace heavy collaborators with no-op mocks before the import.
    monkeypatch.setattr("src.runtime.pa_runtime.LLMProvider",
                        lambda *a, **kw: MagicMock())
    monkeypatch.setattr("src.runtime.pa_runtime.get_model_selector",
                        lambda *a, **kw: MagicMock())
    monkeypatch.setattr("src.runtime.pa_runtime.get_vector_memory",
                        lambda *a, **kw: MagicMock())
    monkeypatch.setattr("src.runtime.pa_runtime.TesterAgent",
                        lambda *a, **kw: MagicMock())
    monkeypatch.setattr("src.runtime.pa_runtime.ResearcherAgent",
                        lambda *a, **kw: MagicMock())
    monkeypatch.setattr("src.runtime.pa_runtime.ArchitectAgent",
                        lambda *a, **kw: MagicMock())

    class _FakeBus:
        def on_signal(self, _h): pass
    monkeypatch.setattr("src.runtime.signal_bus.get_signal_bus",
                        lambda: _FakeBus())
    monkeypatch.setattr("src.runtime.signal_bus.create_github_issue_handler",
                        lambda: (lambda sig: None))

    # Recreate_agents returns (planner, executor) stubs.
    def _mk_llm_provider():
        m = MagicMock()
        m.llm = MagicMock()
        m.recreate_agents.return_value = (MagicMock(), MagicMock())
        m.model_name = "test-model"
        return m
    monkeypatch.setattr("src.runtime.pa_runtime.LLMProvider",
                        lambda *a, **kw: _mk_llm_provider())


def test_markdown_agents_loaded_on_boot(monkeypatch, tmp_path):
    """With a populated config/agents/ dir, runtime init registers every
    valid .md file."""
    _mock_runtime_init_deps(monkeypatch)

    # Ship two synthetic markdown agents in a tmp dir + redirect the
    # loader's default path via monkeypatching load_markdown_agents.
    from src.agents import markdown_loader

    (tmp_path / "utility.md").write_text(
        "---\nname: utility\ndescription: test\n---\nbody\n"
    )
    (tmp_path / "other.md").write_text(
        "---\nname: other\n---\nbody\n"
    )

    original_loader = markdown_loader.load_markdown_agents
    monkeypatch.setattr(
        "src.runtime.pa_runtime.load_markdown_agents",
        lambda _dir: original_loader(tmp_path)
    ) if False else None  # keep the shape clear

    # The runtime imports load_markdown_agents inside __init__; patch
    # that symbol at the module level.
    import src.agents.markdown_loader as ml
    monkeypatch.setattr(ml, "load_markdown_agents",
                        lambda _dir: original_loader(tmp_path))

    from src.runtime.pa_runtime import PARuntime
    rt = PARuntime(mode="pa")
    assert "utility" in rt.markdown_agents
    assert "other" in rt.markdown_agents


def test_markdown_collision_with_core_attr_is_skipped(monkeypatch, tmp_path):
    """A markdown agent named 'planner' would collide with the runtime's
    core self.planner attribute; the loader hook must skip it."""
    _mock_runtime_init_deps(monkeypatch)

    import src.agents.markdown_loader as ml

    # Pretend the loader returns one agent colliding + one not.
    from src.agents.markdown_loader import MarkdownAgent
    def _fake_load(_dir):
        return [
            MarkdownAgent(name="planner", system_prompt="hijack"),
            MarkdownAgent(name="utility_ok", system_prompt="fine"),
        ]
    monkeypatch.setattr(ml, "load_markdown_agents", _fake_load)

    from src.runtime.pa_runtime import PARuntime
    rt = PARuntime(mode="pa")
    assert "planner" not in rt.markdown_agents
    assert "utility_ok" in rt.markdown_agents


def test_loader_failure_does_not_crash_boot(monkeypatch):
    """A broken loader must not prevent the runtime from booting."""
    _mock_runtime_init_deps(monkeypatch)

    import src.agents.markdown_loader as ml
    def _boom(_dir):
        raise RuntimeError("loader on fire")
    monkeypatch.setattr(ml, "load_markdown_agents", _boom)

    from src.runtime.pa_runtime import PARuntime
    rt = PARuntime(mode="pa")
    assert rt.markdown_agents == {}
    assert hasattr(rt, "planner")  # core runtime still initialised


def test_missing_dir_is_silent_noop(monkeypatch):
    """No config/agents/ dir at all → markdown_agents is empty dict, no error."""
    _mock_runtime_init_deps(monkeypatch)

    import src.agents.markdown_loader as ml
    monkeypatch.setattr(ml, "load_markdown_agents", lambda _dir: [])

    from src.runtime.pa_runtime import PARuntime
    rt = PARuntime(mode="pa")
    assert rt.markdown_agents == {}


def test_shipped_summariser_registers_on_real_boot():
    """Light sanity: when config/agents/summariser.md exists (it does
    on this branch), loading it via the actual module path returns the
    expected agent."""
    from src.agents.markdown_loader import load_markdown_agents
    agents = load_markdown_agents("config/agents")
    names = {a.name for a in agents}
    assert "summariser" in names
