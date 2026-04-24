"""Tests for SkillRegistry + Coder deferred-schema wiring (focus_012 increment 1)."""
from unittest.mock import patch

import pytest


def _registry():
    from src.skills.registry import SkillRegistry
    # Fresh instance — avoid leaking test registrations across cases.
    r = SkillRegistry()
    r._register_builtins()
    return r


def test_builtin_skills_all_registered():
    r = _registry()
    expected = {
        "file_skill", "git_skill", "db_skill", "email_skill",
        "web_search_skill", "browser_skill", "github_skill",
        "mcp_client", "dependency_skill", "page_extractor",
    }
    assert expected.issubset(set(r.names()))


def test_index_text_default_is_single_line_compact():
    r = _registry()
    idx = r.index_text()
    # Compact default: first line is one "AVAILABLE SKILLS: a, b, c" line,
    # followed by a pointer to schema_text for lazy fetch.
    head = idx.splitlines()[0]
    assert head.startswith("AVAILABLE SKILLS:")
    assert "file_skill" in head and "git_skill" in head
    # Descriptions live only in verbose mode — keep the compact form small.
    assert "atomic file writes" not in head
    assert len(idx) < 500


def test_index_text_verbose_has_descriptions():
    r = _registry()
    idx = r.index_text(verbose=True)
    assert "file_skill — atomic file writes" in idx
    lines = idx.splitlines()
    assert len(lines) == 1 + len(r.names())


def test_index_tag_filter():
    r = _registry()
    research_idx = r.index_text(tag="research")
    assert "browser_skill" in research_idx
    assert "web_search_skill" in research_idx
    # Non-research skill should not appear.
    assert "git_skill" not in research_idx


def test_register_custom_skill_then_discover():
    r = _registry()
    r.register("fake_skill", "demo description", lambda: object(), tags=["custom"])
    assert "fake_skill" in r.names()
    # Compact index carries names only; verbose carries descriptions.
    assert "fake_skill" in r.index_text()
    assert "demo description" in r.index_text(verbose=True)
    assert "fake_skill" in r.index_text(tag="custom")


def test_schema_text_unknown_skill_graceful():
    r = _registry()
    schema = r.schema_text(["no_such_skill"])
    assert "unknown skill" in schema


def test_get_singleton_returns_same_instance():
    from src.skills.registry import get_skill_registry
    a = get_skill_registry()
    b = get_skill_registry()
    assert a is b


# --- Coder system-prompt transform ---

def _reload_coder_prompt(overrides: dict) -> str:
    """Re-resolve CODER_SYSTEM_PROMPT with the given YAML overrides applied."""
    import importlib
    import yaml
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "src" / "agents" / "coder.yaml"
    raw = yaml.safe_load(path.read_text())
    raw.setdefault("skills", {}).update(overrides)

    from src.agents import coder as coder_mod
    return coder_mod._resolve_system_prompt(raw["system_prompt"], raw)


@pytest.fixture
def _no_promoted_invariants(tmp_path, monkeypatch):
    """Isolate focus_012's eager/deferred contract from M2 promotions.

    `_resolve_system_prompt` appends `coder_promotions.yaml` invariants
    in BOTH eager and deferred paths (PR #356). That append is orthogonal
    to focus_012's skill-schema transform — these tests assert prompt
    shape under that transform alone, so we point the resolver at an
    empty promotions file for the duration of each test.
    """
    from src.agents import coder as coder_mod
    empty = tmp_path / "coder_promotions.yaml"
    empty.write_text("invariants: []\n")
    monkeypatch.setattr(coder_mod, "_PROMOTIONS_PATH", empty)


def test_eager_load_true_is_byte_identical_default(_no_promoted_invariants):
    import yaml
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "src" / "agents" / "coder.yaml"
    raw = yaml.safe_load(path.read_text())
    out = _reload_coder_prompt({"eager_load": True})
    assert out == raw["system_prompt"], "default mode must not alter the prompt"


def test_eager_load_false_strips_mcp_block_and_adds_index(_no_promoted_invariants):
    import yaml
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "src" / "agents" / "coder.yaml"
    raw = yaml.safe_load(path.read_text())

    before = raw["system_prompt"]
    after = _reload_coder_prompt({"eager_load": False})

    assert "MCP LAYER:" not in after, "MCP paragraph should be stripped in deferred mode"
    assert "AVAILABLE SKILLS" in after, "skill registry index should be injected"

    # Deferred mode must be strictly smaller than eager for a non-trivial cut.
    assert len(after) < len(before)

    # Sanity: the load-bearing MANDATORY RULES are still present.
    assert "MANDATORY RULES" in after
    assert "Handoff to tester" in after


def test_deferred_mode_reduction_is_measurable(_no_promoted_invariants):
    """Focus_012 ship criterion: prompt size drops on a trivial task.

    The original focus_012 spec aspires to >=30%, but the only prompt
    content this increment can safely defer today is the 327-char
    MCP-LAYER paragraph (other paragraphs are load-bearing behavior
    rules). Initial realised reduction was ~6% for the Coder system
    prompt in isolation; as the skill registry grows, the injected index
    partially offsets that win (currently ~4.7% with 12 registered
    skills). The full per-turn prompt size delta will be larger once
    other agents migrate and the registry is shared across prompts.

    This test locks in a conservative 4% floor so future edits don't
    silently regress the win. Registering substantially more skills
    without shortening the injected index may force a follow-up.
    """
    import yaml
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "src" / "agents" / "coder.yaml"
    raw = yaml.safe_load(path.read_text())
    before = raw["system_prompt"]
    after = _reload_coder_prompt({"eager_load": False})
    assert (len(before) - len(after)) / len(before) > 0.04
