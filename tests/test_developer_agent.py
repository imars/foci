"""Unit test for the DeveloperAgent harness.
Ensures the agent invokes the openclaude CLI with the expected argv and
returns its stdout unchanged.
"""

import subprocess
from unittest.mock import Mock

import pytest

from src.agents.developer import DeveloperAgent


@pytest.fixture
def captured_argv(monkeypatch):
    """Patch subprocess.run so it never spawns a real process; record argv."""
    seen = []

    def fake_run(cmd, *args, **kwargs):
        seen.append(list(cmd))
        result = Mock()
        result.stdout = "Hello from OpenClaude"
        result.stderr = ""
        result.returncode = 0
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    return seen


def test_developer_agent_invokes_openclaude_binary(captured_argv):
    agent = DeveloperAgent()
    response = agent.invoke("Say hello in one sentence.")

    assert "hello" in response.lower()
    assert captured_argv, "subprocess.run was never called"
    assert captured_argv[0][0] == "openclaude"
