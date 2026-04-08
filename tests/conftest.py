"""Shared fixtures for foci test suite."""
import json
import os
import sys
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "integration: tests that hit real Ollama models (slow)")


# ---------------------------------------------------------------------------
# Ollama availability
# ---------------------------------------------------------------------------

def _ollama_running() -> bool:
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
        data = json.loads(req.read())
        return bool(data.get("models"))
    except Exception:
        return False


_OLLAMA_UP = None

@pytest.fixture(scope="session")
def ollama_available():
    """Skip test if Ollama is not running or has no models."""
    global _OLLAMA_UP
    if _OLLAMA_UP is None:
        _OLLAMA_UP = _ollama_running()
    if not _OLLAMA_UP:
        pytest.skip("Ollama not available")


def _ollama_has_model(name: str) -> bool:
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
        data = json.loads(req.read())
        installed = [m["name"] for m in data.get("models", [])]
        return any(name in m for m in installed)
    except Exception:
        return False


@pytest.fixture(scope="session")
def has_qwen3_1_7b(ollama_available):
    if not _ollama_has_model("qwen3:1.7b"):
        pytest.skip("qwen3:1.7b not installed")


@pytest.fixture(scope="session")
def has_qwen3_4b(ollama_available):
    if not _ollama_has_model("qwen3:4b"):
        pytest.skip("qwen3:4b not installed")


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

class MockLLMResponse:
    """Mimics a LangChain LLM response with .content attribute."""
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


class MockLLM:
    """Fake LLM that returns canned responses. Supports invoke() and ainvoke()."""
    def __init__(self, responses: list[str] | str):
        if isinstance(responses, str):
            responses = [responses]
        self._responses = responses
        self._call_count = 0

    def invoke(self, prompt, **kwargs):
        resp = self._responses[min(self._call_count, len(self._responses) - 1)]
        self._call_count += 1
        return MockLLMResponse(resp)

    async def ainvoke(self, prompt, **kwargs):
        return self.invoke(prompt, **kwargs)

    def bind_tools(self, tools):
        return self


@pytest.fixture
def mock_llm():
    """Factory fixture: mock_llm("response") or mock_llm(["r1", "r2"])."""
    def _factory(responses):
        return MockLLM(responses)
    return _factory


# ---------------------------------------------------------------------------
# Agent state helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_state():
    """Factory for minimal AgentState dicts."""
    def _factory(**overrides):
        state = {
            "messages": [],
            "current_role": "coder",
            "focus_id": "test-focus",
            "focus_branch": "main",
            "coder_consecutive_no_tool": 0,
            "tester_attempts": 0,
            "success": False,
            "final_artifact": None,
            "focus_manifest": None,
            "research_report": None,
            "generated_manifest": None,
            "next_role": "coder",
            "llm_stats": {},
            "task_id": "test-task",
            "current_focus_id": "test-focus",
            "cycles": 0,
            "user_query": "Create an interactive counter web page",
            "target_filename": "counter.html",
            "tester_feedback": None,
            "last_tester_error": None,
            "current_model": None,
            "build_steps": None,
            "current_step_index": None,
            "current_step": None,
            "task_slug": "counter-app",
            "output_version": 0,
        }
        state.update(overrides)
        return state
    return _factory


# ---------------------------------------------------------------------------
# Temporary output directory
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_output_dir(tmp_path):
    """Create a versioned output directory structure."""
    slug_dir = tmp_path / "out" / "test-task"
    v1_dir = slug_dir / "v1"
    v1_dir.mkdir(parents=True)
    return tmp_path


# ---------------------------------------------------------------------------
# Sample HTML content at various quality levels
# ---------------------------------------------------------------------------

VALID_COUNTER_HTML = """\
<!DOCTYPE html>
<html>
<head><title>Counter</title></head>
<body>
<div id="count">0</div>
<button onclick="increment()">Click me</button>
<script>
let count = 0;
function increment() {
    count++;
    document.getElementById('count').textContent = count;
}
</script>
</body>
</html>"""

TRUNCATED_HTML = """\
<!DOCTYPE html>
<html>
<head><title>Counter</title></head>
<body>
<div id="count">0</div>"""

MINIMAL_HTML = "<!DOCTYPE html><html><body>hi</body></html>"

BROKEN_PYTHON = "def foo(\n    return 42"

VALID_PYTHON = """\
def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

if __name__ == '__main__':
    for i in range(10):
        print(fibonacci(i))
"""


# ---------------------------------------------------------------------------
# Results directory for integration tests
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent / "results"

@pytest.fixture(scope="session")
def results_dir():
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR
