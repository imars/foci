"""Unit tests for coder helpers — code extraction, validation, prompt building."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.coder import _extract_code, _validate_content, _BOOTSTRAP, INCREMENTAL_PROMPT, TEXT_EXTRACTION_PROMPT
from src.agents.coder import CoderAgent


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

class TestExtractCode:
    def test_markdown_html_fence(self):
        text = "```html\n<!DOCTYPE html>\n<html></html>\n```"
        result = _extract_code(text)
        assert result.startswith("<!DOCTYPE html>")
        assert "```" not in result

    def test_markdown_python_fence(self):
        text = "```python\ndef foo():\n    return 42\n```"
        result = _extract_code(text)
        assert result.startswith("def foo():")

    def test_raw_code_passthrough(self):
        text = "<!DOCTYPE html>\n<html>\n<body>hi</body>\n</html>"
        result = _extract_code(text)
        assert "<!DOCTYPE html>" in result

    def test_multiple_blocks_first_wins(self):
        text = "```js\nalert(1)\n```\nsome text\n```js\nalert(2)\n```"
        result = _extract_code(text)
        assert "alert(1)" in result

    def test_empty_input(self):
        assert _extract_code("") is None
        assert _extract_code(None) is None

    def test_only_fences_no_content(self):
        text = "```\n\n```"
        result = _extract_code(text)
        # Should return None or empty since there's no real content
        assert result is None or result.strip() == ""


# ---------------------------------------------------------------------------
# Content validation
# ---------------------------------------------------------------------------

class TestValidateContent:
    def test_valid_html(self):
        content = "<!DOCTYPE html><html><head><title>Test</title></head><body><p>Hello world content that is long enough</p></body></html>" + " " * 100
        is_valid, msg = _validate_content(content, "page.html", _BOOTSTRAP)
        assert is_valid
        assert msg == ""

    def test_html_too_short(self):
        content = "<html>hi</html>"
        is_valid, msg = _validate_content(content, "page.html", _BOOTSTRAP)
        assert not is_valid
        assert "short" in msg.lower() or "bytes" in msg

    def test_html_truncated(self):
        content = "<!DOCTYPE html><html><body>" + "x" * 300
        is_valid, msg = _validate_content(content, "page.html", _BOOTSTRAP)
        assert not is_valid
        assert "</html>" in msg

    def test_valid_python(self):
        content = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n" + " " * 50
        is_valid, msg = _validate_content(content, "app.py", _BOOTSTRAP)
        assert is_valid

    def test_python_syntax_error(self):
        content = "def foo(\n    return 42\n" + " " * 100
        is_valid, msg = _validate_content(content, "app.py", _BOOTSTRAP)
        assert not is_valid
        assert "syntax" in msg.lower()

    def test_empty_content(self):
        is_valid, msg = _validate_content("", "page.html", _BOOTSTRAP)
        assert not is_valid

    def test_trivially_short(self):
        is_valid, msg = _validate_content("x = 1", "app.py", _BOOTSTRAP)
        assert not is_valid


# ---------------------------------------------------------------------------
# Prompt building (verifies domain rules and step context injection)
# ---------------------------------------------------------------------------

class TestPromptBuilding:
    """Test that CoderAgent prompt builders include the right context.
    We instantiate with a minimal mock that satisfies LangChain's Runnable check."""

    @pytest.fixture(autouse=True)
    def _chdir(self, monkeypatch):
        """Knowledge loader needs project root as CWD."""
        monkeypatch.chdir(Path(__file__).parent.parent)
        import src.runtime.knowledge as k
        k._cache = None

    @pytest.fixture
    def coder(self):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda

        # Create a fake LLM that is also a LangChain Runnable
        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[])
        return agent

    def test_initial_prompt_includes_task(self, coder):
        prompt = coder._build_initial_prompt("Create a counter page", "counter.html")
        assert "counter" in prompt.lower()
        assert "counter.html" in prompt

    def test_initial_prompt_includes_domain_rules(self, coder):
        prompt = coder._build_initial_prompt("Create a click counter page", "counter.html")
        assert "getElementById" in prompt or "DOMAIN-SPECIFIC" in prompt

    def test_incremental_prompt_includes_existing_code(self, coder):
        existing = "<!DOCTYPE html><html><body>old</body></html>"
        prompt = coder._build_incremental_prompt(
            "counter page", "counter.html", existing,
            "Missing button element"
        )
        assert "old" in prompt
        assert "Missing button" in prompt
        assert "counter.html" in prompt

    def test_incremental_prompt_includes_step_context(self, coder):
        existing = "<!DOCTYPE html><html></html>"
        step = {"step": "Add a button", "test": "<button, onclick"}
        prompt = coder._build_incremental_prompt(
            "counter", "counter.html", existing,
            "Missing button", current_step=step
        )
        assert "CURRENT BUILD STEP" in prompt
        assert "ACCEPTANCE TEST" in prompt
        assert "<button" in prompt

    def test_step_context_empty_when_no_step(self, coder):
        result = coder._step_context(None)
        assert result == ""

    def test_step_context_formats_step(self, coder):
        step = {"step": "Add button", "test": "<button, onclick"}
        result = coder._step_context(step)
        assert "Add button" in result
        assert "<button" in result
