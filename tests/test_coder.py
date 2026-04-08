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


# ---------------------------------------------------------------------------
# Diff-mode: _should_use_diff_mode
# ---------------------------------------------------------------------------

class TestShouldUseDiffMode:
    """Test the diff-mode decision logic."""

    @pytest.fixture
    def coder_with_selector(self, mock_llm):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda
        from src.runtime.model_selector import ModelSelector

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        selector = ModelSelector()
        selector._models_cache = [
            {"name": "qwen3:1.7b", "params_b": 1.7, "family": "qwen3", "quantization": "Q4", "slow_reasoning": False},
            {"name": "qwen3:4b", "params_b": 4.0, "family": "qwen3", "quantization": "Q4", "slow_reasoning": False},
            {"name": "llama3.2:latest", "params_b": 8.0, "family": "llama", "quantization": "Q4", "slow_reasoning": False},
        ]

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[], model_selector=selector)
        return agent

    def test_small_model_large_file(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("qwen3:1.7b", 1000) is True

    def test_small_model_small_file(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("qwen3:1.7b", 200) is False

    def test_large_model(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("llama3.2:latest", 2000) is False

    def test_medium_model_large_file(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("qwen3:4b", 1500) is True

    def test_cloud_model_never(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("deepseek-v3.1:671b-cloud", 5000) is False

    def test_remote_model_never(self, coder_with_selector):
        assert coder_with_selector._should_use_diff_mode("__openrouter__", 5000) is False

    def test_no_selector(self, mock_llm):
        from unittest.mock import patch
        from langchain_core.runnables import RunnableLambda
        from unittest.mock import MagicMock

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[], model_selector=None)
        assert agent._should_use_diff_mode("qwen3:1.7b", 1000) is False


# ---------------------------------------------------------------------------
# Diff-mode: _splice_snippet
# ---------------------------------------------------------------------------

class TestSpliceSnippet:
    """Test the code splicing logic."""

    @pytest.fixture
    def coder(self, mock_llm):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[])
        return agent

    def test_splice_js_before_script_close(self, coder):
        existing = '<!DOCTYPE html><html><body><script>var x = 1;</script></body></html>'
        snippet = 'function increment() { x++; }'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert "function increment" in result
        assert result.index("function increment") < result.index("</script>")

    def test_splice_html_element_before_script(self, coder):
        existing = '<!DOCTYPE html><html><body><script>var x=1;</script></body></html>'
        snippet = '<div id="counter">0</div>'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert 'id="counter"' in result
        assert result.index('id="counter"') < result.index("<script")

    def test_splice_python_appends(self, coder):
        existing = "def foo():\n    return 1\n"
        snippet = "def bar():\n    return 2"
        result = coder._splice_snippet(existing, snippet, "app.py")
        assert "def foo" in result
        assert "def bar" in result
        assert result.index("def bar") > result.index("def foo")

    def test_splice_preserves_existing(self, coder):
        existing = '<!DOCTYPE html><html><body><script>var original = true;</script></body></html>'
        snippet = 'var added = true;'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert "var original = true" in result
        assert "var added = true" in result


# ---------------------------------------------------------------------------
# Diff-mode: _build_diff_prompt
# ---------------------------------------------------------------------------

class TestBuildDiffPrompt:
    """Test that the diff prompt doesn't include the full existing code."""

    @pytest.fixture(autouse=True)
    def _chdir(self, monkeypatch):
        monkeypatch.chdir(Path(__file__).parent.parent)
        import src.runtime.knowledge as k
        k._cache = None

    @pytest.fixture
    def coder(self, mock_llm):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[])
        return agent

    def test_diff_prompt_no_full_code(self, coder):
        prompt = coder._build_diff_prompt(
            "counter page", "counter.html", 3500,
            "Missing button", {"step": "Add button", "test": "<button, onclick"}
        )
        assert "3500 bytes" in prompt
        assert "ONLY" in prompt
        assert "<!DOCTYPE" not in prompt

    def test_diff_prompt_includes_step(self, coder):
        step = {"step": "Add a rotateFace function", "test": "rotateFace, premultiply"}
        prompt = coder._build_diff_prompt(
            "rubik cube", "rubik.html", 5000,
            "Missing rotateFace", step
        )
        assert "rotateFace" in prompt
        assert "premultiply" in prompt

    def test_diff_prompt_includes_feedback(self, coder):
        prompt = coder._build_diff_prompt(
            "counter", "counter.html", 1000,
            "Missing getElementById", {"step": "Add JS", "test": "getElementById"}
        )
        assert "getElementById" in prompt
