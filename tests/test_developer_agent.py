"""Integration test for the DeveloperAgent harness.
Ensures that the agent can invoke the OpenClaude CLI and returns output.
"""

import pytest
import subprocess
from unittest.mock import Mock

from src.agents.developer import DeveloperAgent

@pytest.fixture
def mock_subprocess_run(monkeypatch):
    def fake_run(cmd, input=None, text=None, capture_output=None, check=None):
        # Simulate a successful CLI call returning a simple message.
        mock = Mock()
        mock.stdout = "Hello from OpenClaude"
        mock.returncode = 0
        return mock
    monkeypatch.setattr(subprocess, "run", fake_run)

@pytest.mark.integration
def test_developer_agent_simple_prompt(mock_subprocess_run):
    agent = DeveloperAgent()
    response = agent.invoke("Say hello in one sentence.")
    assert response
    assert "hello" in response.lower()
