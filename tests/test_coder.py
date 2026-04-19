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

    def test_tool_narration_wrapping_html(self):
        """ADMIN_NOTE/FILE_CONTENT/END_WRITE narration leaked into v1 on
        task 348787d000e0 — the preamble was concatenated before
        <!DOCTYPE html> and written to disk. Strip it."""
        text = (
            "ADMIN_NOTE: I am about to read the repository status, "
            "then edit the file exactly as requested.\n\n"
            "BEGINNING_FILE_READ: out/equation-solver/v1/foo.html\n"
            "END_READ\n\n"
            "BEGINNING_FILE_WRITE: out/equation-solver/v1/foo.html\n"
            "FILE_CONTENT:\n"
            "<!DOCTYPE html>\n<html><body>hello</body></html>\n"
            "END_WRITE\n\n"
            "BEGINNING_GIT_COMMIT: feat: update\n"
            "END_COMMIT\n\n"
            "BEGINNING_GIT_STATUS\n"
            "END_STATUS\n"
        )
        result = _extract_code(text)
        assert result is not None
        assert result.startswith("<!DOCTYPE html>")
        assert "ADMIN_NOTE" not in result
        assert "END_WRITE" not in result
        assert "BEGINNING_GIT_COMMIT" not in result

    def test_tool_narration_wrapping_python(self):
        """FILE_CONTENT: followed by a Python script returns just the Python."""
        text = (
            "ADMIN_NOTE: writing the file now.\n"
            "BEGINNING_FILE_WRITE: app.py\n"
            "FILE_CONTENT:\n"
            "def foo():\n    return 42\n"
            "END_WRITE\n"
        )
        result = _extract_code(text)
        assert result is not None
        assert result.startswith("def foo():")
        assert "FILE_CONTENT" not in result
        assert "END_WRITE" not in result
        assert "ADMIN_NOTE" not in result

    def test_tool_narration_no_file_content_marker(self):
        """Narration without FILE_CONTENT: still strips via body-start scan."""
        text = (
            "ADMIN_NOTE: here's the file.\n"
            "<!DOCTYPE html>\n<html><body>ok</body></html>\n"
            "END_WRITE\n"
        )
        result = _extract_code(text)
        assert result is not None
        assert result.startswith("<!DOCTYPE html>")
        assert "ADMIN_NOTE" not in result
        assert "END_WRITE" not in result

    def test_no_narration_passthrough_unchanged(self):
        """Well-formed input without narration markers is unaffected."""
        text = "<!DOCTYPE html>\n<html>\n<body>hi</body>\n</html>"
        result = _extract_code(text)
        assert result == text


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

    def test_splice_dedupes_form_wholesale_replacement(self, coder):
        """When snippet contains a full <form> and existing has exactly one,
        the old form is removed so the splice replaces instead of stacking."""
        existing = (
            '<!DOCTYPE html><html><body>'
            '<form id="old"><input name="a"></form>'
            '<script>var x=1;</script></body></html>'
        )
        snippet = '<form id="new"><input name="a"><input name="b"></form>'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert result.count("<form") == 1
        assert 'id="new"' in result
        assert 'id="old"' not in result

    def test_splice_dedupes_style_wholesale_replacement(self, coder):
        existing = (
            '<!DOCTYPE html><html><head>'
            '<style>body { color: red; }</style></head>'
            '<body><script>var x=1;</script></body></html>'
        )
        snippet = '<style>body { color: blue; font-size: 16px; }</style>'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert result.count("<style") == 1
        assert "color: blue" in result
        assert "color: red" not in result

    def test_splice_does_not_dedupe_when_multiple_forms_exist(self, coder):
        """Files with multiple legitimate forms are left untouched — we
        can't safely guess which one to replace."""
        existing = (
            '<!DOCTYPE html><html><body>'
            '<form id="search"><input></form>'
            '<form id="login"><input></form>'
            '<script>var x=1;</script></body></html>'
        )
        snippet = '<form id="new"><input></form>'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert result.count("<form") == 3
        assert 'id="search"' in result
        assert 'id="login"' in result

    def test_splice_does_not_dedupe_when_snippet_has_no_form(self, coder):
        """Dedupe only activates when the snippet itself is offering a
        replacement. A pure-JS snippet must never touch existing forms."""
        existing = (
            '<!DOCTYPE html><html><body>'
            '<form id="keep"><input></form>'
            '<script>var x=1;</script></body></html>'
        )
        snippet = 'function validate() { return true; }'
        result = coder._splice_snippet(existing, snippet, "page.html")
        assert 'id="keep"' in result
        assert "validate" in result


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


# ---------------------------------------------------------------------------
# Tool mode: _apply_edits_in_memory — surgical SEARCH/REPLACE edits
# ---------------------------------------------------------------------------

class TestApplyEditsInMemory:
    """In-memory edit application: LLM returns JSON edits, we apply to a string."""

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

    def _fake_llm(self, response_text):
        """Build a stub LLM whose .invoke returns response_text as .content."""
        from unittest.mock import MagicMock
        class _Stub:
            def invoke(self_inner, _prompt):
                m = MagicMock()
                m.content = response_text
                return m
        return _Stub()

    def test_single_edit_applies(self, coder):
        existing = '<form><button onclick="save()">Save</button></form>'
        llm = self._fake_llm(
            '{"edits": [{"old_string": "<button onclick=\\"save()\\">",'
            ' "new_string": "<button type=\\"button\\" onclick=\\"save()\\">"}]}'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "page.html", "fix missing type=button", llm)
        assert err is None
        assert edited is not None
        assert 'type="button"' in edited
        assert len(applied) == 1

    def test_fenced_json_tolerated(self, coder):
        existing = "def foo():\n    return 1\n"
        llm = self._fake_llm(
            '```json\n{"edits": [{"old_string": "return 1", "new_string": "return 42"}]}\n```'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "app.py", "return 42 instead", llm)
        assert err is None
        assert "return 42" in edited
        assert len(applied) == 1

    def test_think_tags_stripped(self, coder):
        existing = "hello world"
        llm = self._fake_llm(
            '<think>I should replace hello</think>'
            '{"edits": [{"old_string": "hello", "new_string": "hi"}]}'
        )
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "shorten", llm)
        assert err is None
        assert edited == "hi world"

    def test_missing_old_string_rejected(self, coder):
        existing = "alpha beta"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "gamma", "new_string": "delta"}]}'
        )
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert edited is None
        assert err is not None
        assert "not found" in err

    def test_empty_old_string_rejected(self, coder):
        existing = "alpha"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "", "new_string": "beta"}]}'
        )
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert edited is None
        assert err is not None
        assert "old_string" in err

    def test_non_unique_without_replace_all_rejected(self, coder):
        existing = "x x x"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "x", "new_string": "y"}]}'
        )
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert edited is None
        assert "3 times" in err

    def test_replace_all_applies_everywhere(self, coder):
        existing = "x x x"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "x", "new_string": "y", "replace_all": true}]}'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert err is None
        assert edited == "y y y"
        assert applied[0]["occurrences"] == 3

    def test_identical_old_new_rejected(self, coder):
        existing = "hello"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "hello", "new_string": "hello"}]}'
        )
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert edited is None
        assert "identical" in err

    def test_idempotent_when_new_already_present(self, coder):
        existing = "def bar(): return 42\n"
        llm = self._fake_llm(
            '{"edits": [{"old_string": "return 1", "new_string": "return 42"}]}'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "app.py", "x", llm)
        assert err is None
        assert edited == existing
        assert applied[0]["idempotent"] is True

    def test_invalid_json_returns_error(self, coder):
        existing = "hello"
        llm = self._fake_llm("not json at all, sorry")
        edited, _applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert edited is None
        assert "invalid JSON" in err

    def test_multi_edit_applies_in_order(self, coder):
        existing = "A\nB\nC\n"
        llm = self._fake_llm(
            '{"edits": ['
            '{"old_string": "A", "new_string": "AA"},'
            '{"old_string": "C", "new_string": "CC"}'
            ']}'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm)
        assert err is None
        assert edited == "AA\nB\nCC\n"
        assert len(applied) == 2

    def test_max_edits_truncates(self, coder):
        existing = "abcde"
        llm = self._fake_llm(
            '{"edits": ['
            '{"old_string": "a", "new_string": "A"},'
            '{"old_string": "b", "new_string": "B"},'
            '{"old_string": "c", "new_string": "C"}'
            ']}'
        )
        edited, applied, err = coder._apply_edits_in_memory(
            existing, "x.txt", "x", llm, max_edits=2)
        assert err is None
        assert edited == "ABcde"
        assert len(applied) == 2

    def test_prior_error_injected_into_retry_prompt(self, coder):
        """Retry path must include the prior_error so the model can correct."""
        captured = {}

        class _PromptCapturingLLM:
            def invoke(self_inner, prompt):
                captured["prompt"] = prompt
                from unittest.mock import MagicMock
                m = MagicMock()
                m.content = '{"edits": [{"old_string": "a", "new_string": "b"}]}'
                return m

        llm = _PromptCapturingLLM()
        coder._apply_edits_in_memory(
            "a", "x.txt", "task", llm,
            prior_error="old_string must be a non-empty string",
        )
        assert "previous attempt FAILED" in captured["prompt"]
        assert "non-empty" in captured["prompt"]

    def test_no_prior_error_no_retry_block(self, coder):
        captured = {}

        class _PromptCapturingLLM:
            def invoke(self_inner, prompt):
                captured["prompt"] = prompt
                from unittest.mock import MagicMock
                m = MagicMock()
                m.content = '{"edits": [{"old_string": "a", "new_string": "b"}]}'
                return m

        llm = _PromptCapturingLLM()
        coder._apply_edits_in_memory("a", "x.txt", "task", llm)
        assert "previous attempt FAILED" not in captured["prompt"]


# ---------------------------------------------------------------------------
# Tool mode routing: _should_use_tool_mode
# ---------------------------------------------------------------------------

class TestShouldUseToolMode:
    """Gate logic for tool-mode activation."""

    @pytest.fixture(autouse=True)
    def _chdir(self, monkeypatch):
        monkeypatch.chdir(Path(__file__).parent.parent)
        import src.runtime.knowledge as k
        k._cache = None

    def _coder_with_model_selector(self, model_params_b: float):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm

        ms = MagicMock()
        ms.get_model_params = lambda _name: model_params_b

        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[], model_selector=ms)
        return agent

    def test_small_model_large_file_yes(self):
        coder = self._coder_with_model_selector(4.0)
        assert coder._should_use_tool_mode("qwen3:4b", 5000) is True

    def test_tiny_file_no(self):
        coder = self._coder_with_model_selector(4.0)
        assert coder._should_use_tool_mode("qwen3:4b", 50) is False

    def test_sub_3b_model_no(self):
        """Very small models (1.7B) can't reliably emit SEARCH/REPLACE JSON."""
        coder = self._coder_with_model_selector(1.7)
        assert coder._should_use_tool_mode("qwen3:1.7b", 5000) is False

    def test_exactly_3b_yes(self):
        """Floor is inclusive at 3B (the default min)."""
        coder = self._coder_with_model_selector(3.0)
        assert coder._should_use_tool_mode("some-3b-model", 5000) is True

    def test_cloud_model_no(self):
        coder = self._coder_with_model_selector(671.0)
        assert coder._should_use_tool_mode("deepseek-v3.1:671b-cloud", 5000) is False

    def test_openrouter_sentinel_no(self):
        coder = self._coder_with_model_selector(0)
        assert coder._should_use_tool_mode("__openrouter__", 5000) is False

    def test_oversized_local_model_no(self):
        coder = self._coder_with_model_selector(70.0)
        assert coder._should_use_tool_mode("qwen3:70b", 5000) is False

    def test_no_model_selector_no(self):
        from unittest.mock import patch, MagicMock
        from langchain_core.runnables import RunnableLambda

        fake_llm = RunnableLambda(lambda x: MagicMock(content="fake", tool_calls=[]))
        fake_llm.bind_tools = lambda tools: fake_llm
        with patch("src.agents.coder.get_llm", return_value=fake_llm), \
             patch("src.agents.coder.ALL_TOOLS", []):
            agent = CoderAgent(llm=fake_llm, tools=[])
        assert agent._should_use_tool_mode("qwen3:4b", 5000) is False

    # ── Iterative-refinement relaxation (fix for equation-editor T5/T8/T10) ──
    # Cloud models drop prior fixes on full-rewrite refinement turns. When
    # is_iterative=True, tool mode is higher-value than regeneration — allow it
    # for both cloud and oversized-local models, bypassing the param-size floor
    # for cloud (remote models are known-capable of emitting valid JSON).

    def test_cloud_model_iterative_yes(self):
        coder = self._coder_with_model_selector(671.0)
        assert coder._should_use_tool_mode(
            "deepseek-v3.1:671b-cloud", 5000, is_iterative=True) is True

    def test_openrouter_sentinel_iterative_yes(self):
        coder = self._coder_with_model_selector(0)
        assert coder._should_use_tool_mode(
            "__openrouter__", 5000, is_iterative=True) is True

    def test_cloud_iterative_still_respects_min_bytes(self):
        # A file too small to be worth surgical editing gets full rewrite
        # even on iterative refinement.
        coder = self._coder_with_model_selector(671.0)
        assert coder._should_use_tool_mode(
            "deepseek-v3.1:671b-cloud", 50, is_iterative=True) is False

    def test_oversized_local_model_iterative_still_no(self):
        # Local models above the param ceiling stay excluded even on
        # iterative — the cloud-bypass is for remote models, not giant
        # local ones (which are rarely used for refinement loops anyway).
        coder = self._coder_with_model_selector(70.0)
        assert coder._should_use_tool_mode(
            "qwen3:70b", 5000, is_iterative=True) is False

    def test_sub_3b_model_iterative_still_no(self):
        # Very small local models can't emit valid SEARCH/REPLACE JSON
        # even on iterative — the param floor stays.
        coder = self._coder_with_model_selector(1.7)
        assert coder._should_use_tool_mode(
            "qwen3:1.7b", 5000, is_iterative=True) is False

    def test_default_is_iterative_false(self):
        # Callers that predate the kwarg keep their old behavior.
        coder = self._coder_with_model_selector(671.0)
        assert coder._should_use_tool_mode(
            "deepseek-v3.1:671b-cloud", 5000) is False
