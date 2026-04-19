# tests/test_produce_implementation.py
"""
Test 2: Produce a working foci implementation from the given focuses.

Proves that given the full set of focus files (focus_001..008), the
self-improvement cycle produces runnable Python code implementing the
foci framework.

Mocked tests use deterministic mock agents with pre-recorded responses.
Live tests hit a real LLM and validate the output is valid Python.
"""
import sys
import ast
import json
import os
import pytest
import yaml
from pathlib import Path
from typing import Dict, Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ═══════════════════════════════════════════════════════════════════════════════
# MOCKED TESTS (no LLM, deterministic mock agents)
# ═══════════════════════════════════════════════════════════════════════════════

class TestProduceImplementationMocked:

    def test_focus_model_parsing(self, focus_001_data):
        """Focus class parses focus_001.yaml with all fields populated."""
        from src.agents.meta.focus_model import Focus

        focus = Focus(focus_001_data)

        assert focus.name is not None and focus.name != "Unnamed Focus"
        assert focus.version is not None
        assert focus.purpose != ""
        assert focus.focus_prompt != ""
        assert focus.success_prompt != ""
        assert focus.coder_guidelines != ""

    def test_focus_prompt_auto_synthesis(self, focus_001_data):
        """Focus auto-synthesizes focus_prompt from purpose/description/phases."""
        from src.agents.meta.focus_model import Focus

        # Remove explicit prompts to force synthesis
        data = dict(focus_001_data)
        data.pop("focus_prompt", None)
        data.pop("success_prompt", None)

        focus = Focus(data)

        assert len(focus.focus_prompt) > 50, "Synthesized focus_prompt should be substantial"
        assert "CRITICAL CODER OUTPUT FORMAT" in focus.focus_prompt, "Should include coder_guidelines"
        assert "SUCCESS" in focus.success_prompt or "FAILURE" in focus.success_prompt

    def test_focus_increment_version(self):
        """Version incrementing works for semver and simple versions."""
        from src.agents.meta.focus_model import Focus

        focus = Focus({"name": "test", "version": "0.4.0"})
        focus.increment_version()
        assert focus.version == "0.4.1"

        focus2 = Focus({"name": "test", "version": "1"})
        focus2.increment_version()
        assert focus2.version == "1.1"

    def test_focus_to_dict_roundtrip(self, focus_001_data):
        """Focus.to_dict() preserves all key fields including coder_guidelines."""
        from src.agents.meta.focus_model import Focus

        focus = Focus(focus_001_data)
        d = focus.to_dict()

        assert "name" in d
        assert "focus_prompt" in d
        assert "success_prompt" in d
        assert "coder_guidelines" in d
        assert d["name"] == focus.name
        assert d["version"] == focus.version

    def test_parse_coder_response_canonical(self):
        """_parse_coder_response handles canonical {"changes": [...]} format."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

        agent = FociAgent(MinimalSkillRegistry(), MinimalAgentRegistry())

        response = {
            "changes": [
                {"file": "meta/src/agents/meta/focus_model.py", "content": "# code here"},
                {"file": "meta/src/agents/meta/foci_agent.py", "content": "# more code"},
            ]
        }
        result = agent._parse_coder_response(response)
        assert len(result) == 2
        assert "meta/src/agents/meta/focus_model.py" in result

    def test_parse_coder_response_legacy(self):
        """_parse_coder_response handles legacy {"path": "content"} format."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

        agent = FociAgent(MinimalSkillRegistry(), MinimalAgentRegistry())

        response = {"src/foo.py": "# code"}
        result = agent._parse_coder_response(response)
        assert "src/foo.py" in result

    def test_parse_coder_response_json_string(self):
        """_parse_coder_response extracts JSON from a string response."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

        agent = FociAgent(MinimalSkillRegistry(), MinimalAgentRegistry())

        response = 'Here is the code:\n```json\n{"changes": [{"file": "meta/src/agents/meta/test.py", "content": "# hi"}]}\n```'
        result = agent._parse_coder_response(response)
        assert len(result) == 1

    def test_parse_coder_response_garbage(self):
        """_parse_coder_response returns {} for garbage input."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

        agent = FociAgent(MinimalSkillRegistry(), MinimalAgentRegistry())

        assert agent._parse_coder_response("this is not json at all") == {}
        assert agent._parse_coder_response(12345) == {}

    def test_evaluate_success_thresholds(self):
        """_evaluate_success: issues → PARTIAL, blockers → FAILURE, 90%+ → SUCCESS."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

        agent = FociAgent(MinimalSkillRegistry(), MinimalAgentRegistry())

        # Full pass → SUCCESS
        agent.cycle_count = 1
        assert agent._evaluate_success({"passed": 1, "total": 1}).startswith("SUCCESS")

        # Issues without blockers → PARTIAL (retry)
        assert agent._evaluate_success({"passed": 0, "total": 1, "issues": ["needs fix"]}).startswith("PARTIAL")

        # Blockers → FAILURE (stop)
        assert agent._evaluate_success({"passed": 0, "total": 1, "blockers": ["crashed"]}).startswith("FAILURE")

        # No issues, no blockers, low coverage → FAILURE
        assert agent._evaluate_success({"passed": 0, "total": 1}).startswith("FAILURE")

    def test_cycle_bootstrap_success(self, focus_001_data, mock_registries):
        """First cycle always returns SUCCESS (bootstrap acceptance)."""
        from src.agents.meta.foci_agent import FociAgent

        skill_reg, agent_reg = mock_registries
        agent = FociAgent(skill_reg, agent_reg)
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()
        assert result.startswith("SUCCESS"), f"Bootstrap cycle should succeed, got: {result}"
        assert agent.cycle_count == 1

    def test_cycle_produces_valid_python(self, focus_001_data, mock_registries, tmp_out_dir):
        """Cycle produces code changes that are valid Python (parseable by ast.parse)."""
        from src.agents.meta.foci_agent import FociAgent

        skill_reg, agent_reg = mock_registries
        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_out_dir)
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()
        assert result.startswith("SUCCESS")

        # Check that written files are valid Python
        meta_dir = tmp_out_dir / "out" / "meta" / "src" / "agents" / "meta"
        if meta_dir.exists():
            for py_file in meta_dir.glob("*.py"):
                content = py_file.read_text(encoding="utf-8")
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    pytest.fail(f"Generated file {py_file.name} has syntax error: {e}")

    def test_cycle_with_all_focuses(self, all_focus_data, mock_registries, tmp_out_dir):
        """Run a cycle for each focus and verify all succeed at bootstrap."""
        from src.agents.meta.foci_agent import FociAgent

        skill_reg, agent_reg = mock_registries

        for focus_data in all_focus_data:
            agent = FociAgent(skill_reg, agent_reg)
            agent.repo_path = str(tmp_out_dir)
            agent.load_focus(focus_data)

            result = agent.run_self_improvement_cycle()
            assert "FAILURE" not in result or "Bootstrap" in result, \
                f"Focus '{focus_data.get('name')}' failed: {result}"

    def test_apply_changes_path_normalization(self, focus_001_data, mock_registries, tmp_out_dir):
        """_apply_changes normalizes paths to meta/src/agents/meta/."""
        from src.agents.meta.foci_agent import FociAgent

        skill_reg, agent_reg = mock_registries
        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_out_dir)
        agent.load_focus(focus_001_data)

        changes = {
            "src/agents/meta/test.py": "# test content",
            "focus_model.py": "# model content",
        }
        agent._apply_changes(changes)

        # Both should end up under meta/src/agents/meta/
        file_skill = skill_reg.get_skill('file_skill')
        git_skill = skill_reg.get_skill('git_skill')
        assert len(git_skill.staged) == 2, f"Expected 2 staged files, got {git_skill.staged}"

    def test_cycle_failure_no_coder(self, focus_001_data, tmp_out_dir):
        """With no coder and bootstrap disabled, cycle returns FAILURE."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
        from tests._mocks import MockPlanner, MockTester, MockFileSkill, MockGitSkill

        skill_reg = MinimalSkillRegistry()
        skill_reg.register('file_skill', MockFileSkill(tmp_out_dir))
        skill_reg.register('git_skill', MockGitSkill())

        agent_reg = MinimalAgentRegistry()
        agent_reg.register_agent('planner', MockPlanner())
        agent_reg.register_agent('coder', None)  # No coder!
        agent_reg.register_agent('tester', MockTester())

        agent = FociAgent(skill_reg, agent_reg)
        agent.use_bootstrap_fallback = False  # Disable fallback
        agent.load_focus(focus_001_data)

        # Cycle #1 bootstrap always succeeds, so test cycle #2
        agent.cycle_count = 1  # Pretend bootstrap done
        result = agent.run_self_improvement_cycle()
        # Should fail because coder is None and bootstrap is disabled
        assert "FAILURE" in result, f"Expected FAILURE without coder, got: {result}"

    def test_max_cycles_guard(self, focus_001_data, tmp_out_dir):
        """Recursion stops after MAX_CYCLES even if tester keeps returning PARTIAL."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
        from tests._mocks import MockPlanner, MockCoder, MockFileSkill, MockGitSkill

        class AlwaysFailTester:
            def test(self, state, manifest):
                return "TESTER FEEDBACK: Still broken\nASSIGNED_ROLE: coder", "coder"

        skill_reg = MinimalSkillRegistry()
        skill_reg.register('file_skill', MockFileSkill(tmp_out_dir))
        skill_reg.register('git_skill', MockGitSkill())

        agent_reg = MinimalAgentRegistry()
        agent_reg.register_agent('planner', MockPlanner())
        agent_reg.register_agent('coder', MockCoder())
        agent_reg.register_agent('tester', AlwaysFailTester())

        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_out_dir)
        agent.MAX_CYCLES = 3
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()
        assert "FAILURE" in result, f"Should fail after max cycles, got: {result}"
        assert "Max cycles" in result, f"Should mention max cycles in failure: {result}"
        assert agent.cycle_count == 3

    def test_feedback_loop_passes_tester_feedback(self, focus_001_data, tmp_out_dir):
        """On retry, tester feedback is available to the next cycle's planner/coder."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
        from tests._mocks import MockCoder, MockFileSkill, MockGitSkill

        captured_states = []

        class CapturingPlanner:
            def plan(self, state, manifest):
                captured_states.append(dict(state))
                return "PLAN: fix issues\nASSIGNED_ROLE: coder", "coder"

        class FailThenPassTester:
            def __init__(self):
                self.call_count = 0
            def test(self, state, manifest):
                self.call_count += 1
                if self.call_count <= 1:
                    return "TESTER FEEDBACK: Missing docstring in Focus class\nASSIGNED_ROLE: coder", "coder"
                return "VALIDATION PASSED: All checks succeeded.\nASSIGNED_ROLE: END", "END"

        skill_reg = MinimalSkillRegistry()
        skill_reg.register('file_skill', MockFileSkill(tmp_out_dir))
        skill_reg.register('git_skill', MockGitSkill())

        agent_reg = MinimalAgentRegistry()
        agent_reg.register_agent('planner', CapturingPlanner())
        agent_reg.register_agent('coder', MockCoder())
        agent_reg.register_agent('tester', FailThenPassTester())

        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_out_dir)
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()

        assert agent.cycle_count == 2, f"Should have retried once, cycle_count={agent.cycle_count}"
        assert result.startswith("SUCCESS"), f"Should succeed on retry, got: {result}"

        # The second planner call should have received tester feedback
        assert len(captured_states) == 2, f"Planner should be called twice, got {len(captured_states)}"
        second_state = captured_states[1]
        assert "Missing docstring" in second_state.get("tester_feedback", ""), \
            f"Second planner call should include tester feedback, got: {second_state.get('tester_feedback')}"

    def test_validate_python_catches_syntax_errors(self, focus_001_data, mock_registries):
        """_validate_python catches syntax errors in generated code."""
        from src.agents.meta.foci_agent import FociAgent

        skill_reg, agent_reg = mock_registries
        agent = FociAgent(skill_reg, agent_reg)

        good_code = {"meta/src/test.py": "x = 1\nprint(x)\n"}
        assert agent._validate_python(good_code) == []

        bad_code = {"meta/src/broken.py": "def foo(\n  broken syntax"}
        issues = agent._validate_python(bad_code)
        assert len(issues) == 1
        assert "Syntax error" in issues[0]


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE TESTS (real LLM via Ollama)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.live
class TestProduceImplementationLive:

    def test_live_cycle_completes(self, focus_001_data, live_llm, tmp_path):
        """Live self-improvement cycle completes without unhandled exception."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
        from src.agents.planner import PlannerAgent
        from src.agents.executor import ExecutorAgent
        from src.agents.tester import TesterAgent
        from tests._mocks import MockFileSkill, MockGitSkill

        skill_reg = MinimalSkillRegistry()
        skill_reg.register('file_skill', MockFileSkill(tmp_path))
        skill_reg.register('git_skill', MockGitSkill())

        agent_reg = MinimalAgentRegistry()
        agent_reg.register_agent('planner', PlannerAgent(llm=live_llm))
        agent_reg.register_agent('coder', ExecutorAgent(llm=live_llm))
        agent_reg.register_agent('tester', TesterAgent(llm=live_llm))

        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_path)
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()

        assert isinstance(result, str), f"Cycle should return a string, got {type(result)}"
        assert any(result.startswith(prefix) for prefix in ["SUCCESS", "PARTIAL", "FAILURE"]), \
            f"Unexpected cycle result: {result}"

    def test_live_cycle_output_is_valid_python(self, focus_001_data, live_llm, tmp_path):
        """Live cycle output files (if any) are valid Python."""
        from src.agents.meta.foci_agent import FociAgent
        from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry
        from src.agents.planner import PlannerAgent
        from src.agents.executor import ExecutorAgent
        from src.agents.tester import TesterAgent
        from tests._mocks import MockFileSkill, MockGitSkill

        skill_reg = MinimalSkillRegistry()
        file_skill = MockFileSkill(tmp_path)
        skill_reg.register('file_skill', file_skill)
        skill_reg.register('git_skill', MockGitSkill())

        agent_reg = MinimalAgentRegistry()
        agent_reg.register_agent('planner', PlannerAgent(llm=live_llm))
        agent_reg.register_agent('coder', ExecutorAgent(llm=live_llm))
        agent_reg.register_agent('tester', TesterAgent(llm=live_llm))

        agent = FociAgent(skill_reg, agent_reg)
        agent.repo_path = str(tmp_path)
        agent.load_focus(focus_001_data)

        result = agent.run_self_improvement_cycle()

        # Check any .py files written under out/
        out_dir = tmp_path / "out"
        if out_dir.exists():
            py_files = list(out_dir.rglob("*.py"))
            for py_file in py_files:
                content = py_file.read_text(encoding="utf-8")
                if len(content.strip()) > 0:
                    try:
                        ast.parse(content)
                    except SyntaxError as e:
                        pytest.fail(f"Live-generated {py_file.name} has syntax error: {e}")

            # If files were produced, they should be non-trivial
            for py_file in py_files:
                content = py_file.read_text(encoding="utf-8")
                line_count = len(content.splitlines())
                if line_count > 0:
                    assert line_count >= 10, \
                        f"Generated {py_file.name} only has {line_count} lines (expected >=10 for non-trivial output)"

    def test_live_planner_routes_correctly(self, focus_001_data, live_llm):
        """Live planner produces a plan and routes to an appropriate next role."""
        from src.agents.planner import PlannerAgent

        planner = PlannerAgent(llm=live_llm)

        state = {
            "messages": [],
            "focus_manifest": focus_001_data,
            "goal": focus_001_data.get("purpose", ""),
        }

        response, next_role = planner.plan(state, focus_001_data)

        assert isinstance(response, str), f"Planner response should be a string, got {type(response)}"
        assert next_role in ("planner", "coder", "tester", "executor", "researcher", "architect", "analyst", "end"), \
            f"Invalid next_role from planner: {next_role}"
        # The planner may route without verbose text, so just verify it chose a valid role
        print(f"Planner routed to: {next_role}, response length: {len(response)}")
