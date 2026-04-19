# tests/conftest.py
"""Shared fixtures for Foci self-improvement tests."""
import sys
import os
import pytest
import yaml
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Tuple, List
from unittest.mock import MagicMock

# Ensure src/ is importable
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ── Pytest markers ──────────────────────────────────────────────────────────

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live: requires a real LLM; skipped unless FOCI_LIVE_TESTS=1 is set",
    )
    config.addinivalue_line("markers", "integration: tests that hit real Ollama models (slow)")


def pytest_collection_modifyitems(config, items):
    """Skip @pytest.mark.live tests unless FOCI_LIVE_TESTS=1.

    Live tests hit a real LLM and routinely exceed the default 20s pytest-timeout,
    which blocks the whole suite on a dev laptop. Opt in explicitly to run them.
    """
    if os.environ.get("FOCI_LIVE_TESTS") == "1":
        return
    skip_live = pytest.mark.skip(reason="live test; set FOCI_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


# ── Focus data fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def focus_001_data() -> Dict[str, Any]:
    """Load the canonical master blueprint."""
    path = PROJECT_ROOT / "config" / "meta" / "focus_001.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def all_focus_data() -> List[Dict[str, Any]]:
    """Load all focus_00*.yaml files (skipping empty ones)."""
    meta_dir = PROJECT_ROOT / "config" / "meta"
    focuses = []
    for path in sorted(meta_dir.glob("focus_0*.yaml")):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data:
            focuses.append(data)
    return focuses


# ── Temporary output directory ───────────────────────────────────────────────

@pytest.fixture
def tmp_out_dir(tmp_path):
    """Provide a temp directory for FileSkill output, with out/ and data/ subdirs."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    meta_dir = out_dir / "meta" / "src" / "agents" / "meta"
    meta_dir.mkdir(parents=True)
    return tmp_path


# ── Mock agents ──────────────────────────────────────────────────────────────

class MockPlanner:
    """Returns a canned plan and routes to coder."""
    def plan(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        return (
            "PLAN: Implement the focus as specified.\n"
            "Step 1: Parse focus definition\n"
            "Step 2: Generate code\n"
            "Step 3: Validate output\n"
            "ASSIGNED_ROLE: coder",
            "coder"
        )


class MockCoder:
    """Returns pre-recorded code changes in canonical format."""
    def execute(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        import json
        changes = {
            "changes": [
                {
                    "file": "meta/src/agents/meta/focus_model.py",
                    "content": (
                        "# src/agents/meta/focus_model.py\n"
                        "\"\"\"Focus data model - test output.\"\"\"\n"
                        "from typing import Dict, Any, Optional, List\n"
                        "from datetime import datetime\n\n"
                        "class Focus:\n"
                        "    def __init__(self, data: Dict[str, Any]):\n"
                        "        self.focus_id = data.get('focus_id')\n"
                        "        self.name = data.get('name', 'Unnamed')\n"
                        "        self.version = str(data.get('version', '1'))\n"
                        "        self.purpose = data.get('purpose', '')\n"
                        "        self.focus_prompt = data.get('focus_prompt', self.purpose)\n"
                        "        self.success_prompt = data.get('success_prompt', 'Judge success.')\n"
                        "        self.agency_level = data.get('agency_level', 'Strict')\n\n"
                        "    def to_dict(self) -> Dict[str, Any]:\n"
                        "        return {'name': self.name, 'version': self.version, 'purpose': self.purpose}\n\n"
                        "    def increment_version(self):\n"
                        "        parts = self.version.split('.')\n"
                        "        parts[-1] = str(int(parts[-1]) + 1)\n"
                        "        self.version = '.'.join(parts)\n"
                    )
                },
                {
                    "file": "meta/src/agents/meta/foci_agent.py",
                    "content": (
                        "# src/agents/meta/foci_agent.py\n"
                        "\"\"\"FociAgent - test output.\"\"\"\n"
                        "from typing import Dict, Any, Optional\n"
                        "import os\n\n"
                        "class FociAgent:\n"
                        "    def __init__(self, skill_registry, agent_registry):\n"
                        "        self.skill_registry = skill_registry\n"
                        "        self.agent_registry = agent_registry\n"
                        "        self.current_focus = None\n"
                        "        self.cycle_count = 0\n\n"
                        "    def load_focus(self, data):\n"
                        "        self.current_focus = data\n\n"
                        "    def run_self_improvement_cycle(self):\n"
                        "        self.cycle_count += 1\n"
                        "        return 'SUCCESS: cycle complete'\n"
                    )
                }
            ]
        }
        return json.dumps(changes), "tester"


class MockTester:
    """Returns validation passed."""
    def test(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        return "VALIDATION PASSED: All checks succeeded.\nASSIGNED_ROLE: END", "END"


class MockTesterFail:
    """Returns validation failure on first call, passes on second."""
    def __init__(self):
        self.call_count = 0

    def test(self, state: Dict[str, Any], focus_manifest: Any) -> Tuple[str, str]:
        self.call_count += 1
        if self.call_count <= 1:
            return "TESTER FEEDBACK: Missing docstring\nASSIGNED_ROLE: coder", "coder"
        return "VALIDATION PASSED: All checks succeeded.\nASSIGNED_ROLE: END", "END"


@pytest.fixture
def mock_planner():
    return MockPlanner()


@pytest.fixture
def mock_coder():
    return MockCoder()


@pytest.fixture
def mock_tester():
    return MockTester()


# ── Mock registries ──────────────────────────────────────────────────────────

class MockFileSkill:
    """FileSkill that writes to a temp directory."""
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir

    def write_file(self, filename: str, content: str, directory: str = "out") -> str:
        path = self.base_dir / directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return str(path)

    def read_file(self, filename: str, directory: str = "out"):
        path = self.base_dir / directory / filename
        if path.exists():
            return path.read_text(encoding="utf-8")
        # Also try as absolute/relative path
        p2 = Path(filename)
        if p2.exists():
            return p2.read_text(encoding="utf-8")
        return None

    def ensure_dir(self, directory: str):
        Path(directory).mkdir(parents=True, exist_ok=True)

    def list_files(self, directory: str = "out") -> list:
        d = self.base_dir / directory
        if d.exists():
            return [f.name for f in d.iterdir() if f.is_file()]
        return []


class MockGitSkill:
    """GitSkill that records calls but does nothing."""
    def __init__(self):
        self.staged = []
        self.commits = []

    def stage_file(self, path: str) -> str:
        self.staged.append(path)
        return f"staged {path}"

    def commit_and_push(self, message: str, branch: str = "main", pr_title: str = None) -> str:
        self.commits.append(message)
        return f"committed: {message}"

    def git_status(self) -> str:
        return "clean"


@pytest.fixture
def mock_registries(tmp_out_dir, mock_planner, mock_coder, mock_tester):
    """Pre-wired MinimalSkillRegistry + MinimalAgentRegistry with mock agents."""
    from src.agents.minimal_registry import MinimalSkillRegistry, MinimalAgentRegistry

    skill_reg = MinimalSkillRegistry()
    skill_reg.register('file_skill', MockFileSkill(tmp_out_dir))
    skill_reg.register('git_skill', MockGitSkill())

    agent_reg = MinimalAgentRegistry()
    agent_reg.register_agent('planner', mock_planner)
    agent_reg.register_agent('coder', mock_coder)
    agent_reg.register_agent('tester', mock_tester)

    return skill_reg, agent_reg


# ── Live LLM fixture ────────────────────────────────────────────────────────

@pytest.fixture
def live_llm():
    """Try to get a real LLM for live tests. Skip if unavailable."""
    try:
        from langchain_ollama import ChatOllama
        # Prefer deepseek-v3.1:671b-cloud, fall back to local models
        for model_name in ["deepseek-v3.1:671b-cloud", "llama3.2:latest", "qwen3:4b"]:
            try:
                llm = ChatOllama(model=model_name, base_url="http://localhost:11434", temperature=0.0)
                llm.invoke("test")
                print(f"Using LLM: {model_name}")
                return llm
            except Exception:
                continue
        pytest.skip("No Ollama models available for live test")
    except ImportError:
        pytest.skip("langchain_ollama not installed")


# ── Decomposition hypothesis fixtures ──────────────────────────────────────

import json
import urllib.request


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


class MockLLMResponse:
    """Mimics a LangChain LLM response with .content attribute."""
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


class DecompositionMockLLM:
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
        return DecompositionMockLLM(responses)
    return _factory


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


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Create a versioned output directory structure."""
    slug_dir = tmp_path / "out" / "test-task"
    v1_dir = slug_dir / "v1"
    v1_dir.mkdir(parents=True)
    return tmp_path


# Sample HTML content at various quality levels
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

BROKEN_JS_HTML = """\
<!DOCTYPE html>
<html>
<head><title>Broken</title></head>
<body>
<script>
var MOVE_TO_ROTATE = {
  'L':['x',-,1],"L'":['x',-1,-1]
};
</script>
</body>
</html>"""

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


RESULTS_DIR = Path(__file__).parent / "results"

@pytest.fixture(scope="session")
def results_dir():
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR
