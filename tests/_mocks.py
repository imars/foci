# tests/_mocks.py
"""Shared mock agents and skills for Foci tests.

Lives as an importable module (``from tests._mocks import ...``) because
pytest does not expose ``conftest.py`` for direct import from test bodies.
Fixtures that wrap these classes stay in ``tests/conftest.py``.
"""
from pathlib import Path
from typing import Any, Dict, Tuple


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
