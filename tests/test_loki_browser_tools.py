"""Tests for Phase 7 browser tools (browser_screenshot, browser_extract_text,
browser_get_page_info, browser_list_tabs, browser_find_elements).

These wrap BrowserSkill (chrome-extension/native-host bridge). Tests
monkeypatch the skill so no real Chrome instance / TCP connection is
required. Covers:
  * Each wrapper returns the expected shape on success
  * Each wrapper translates skill errors / connection failures into a
    flat {"error": ...}
  * Text extraction caps at MAX_BROWSER_TEXT_CHARS
  * Registry membership (in _TOOLS, NOT in _WRITE_TOOLS)
  * describe_lookup + summarize_result coverage for all 5 tools
"""
import pytest

import src.api.loki_tools as lt


# ── Skill stub ─────────────────────────────────────────────────────────────

class _StubBrowserSkill:
    """Replaces BrowserSkill in tests. Each method returns whatever was
    pre-loaded; raising _exc lets us simulate connection failures."""
    def __init__(self):
        self._next_response = {}
        self._exc = None

    def set_response(self, response):
        self._next_response = response
        self._exc = None

    def set_exception(self, exc):
        self._exc = exc

    def _maybe_raise(self):
        if self._exc:
            raise self._exc

    def screenshot(self, tab_id=None):
        self._maybe_raise()
        return self._next_response

    def extract_text(self, selector=None, tab_id=None):
        self._maybe_raise()
        return self._next_response

    def get_page_info(self, tab_id=None):
        self._maybe_raise()
        return self._next_response

    def list_tabs(self):
        self._maybe_raise()
        return self._next_response

    def find_elements(self, query, tab_id=None):
        self._maybe_raise()
        return self._next_response


@pytest.fixture
def stub_browser(monkeypatch):
    stub = _StubBrowserSkill()
    monkeypatch.setattr(lt, "_browser_skill", lambda: stub)
    return stub


# ── browser_screenshot ─────────────────────────────────────────────────────

class TestBrowserScreenshot:
    def test_success(self, stub_browser):
        stub_browser.set_response({
            "image_data_url": "data:image/png;base64,iVBORw0KGgoAAAA"})
        r = lt.browser_screenshot()
        assert "image_data_url" in r
        assert r["image_data_url"].startswith("data:image/png;base64,")

    def test_skill_failure(self, stub_browser):
        stub_browser.set_response({"ok": False, "error": "no active tab"})
        r = lt.browser_screenshot()
        assert "error" in r
        assert "no active tab" in r["error"]

    def test_connection_failure(self, stub_browser):
        stub_browser.set_exception(ConnectionRefusedError("bridge offline"))
        r = lt.browser_screenshot()
        assert "error" in r
        assert "bridge offline" in r["error"]


# ── browser_extract_text ───────────────────────────────────────────────────

class TestBrowserExtractText:
    def test_success(self, stub_browser):
        stub_browser.set_response({"text": "page body content here"})
        r = lt.browser_extract_text()
        assert r["text"] == "page body content here"
        assert r["truncated"] is False
        assert r["selector"] is None

    def test_with_selector(self, stub_browser):
        stub_browser.set_response({"text": "scoped"})
        r = lt.browser_extract_text(selector="main.article")
        assert r["selector"] == "main.article"

    def test_truncation(self, stub_browser):
        long_text = "x" * (lt.MAX_BROWSER_TEXT_CHARS + 1000)
        stub_browser.set_response({"text": long_text})
        r = lt.browser_extract_text()
        assert r["truncated"] is True
        assert len(r["text"]) == lt.MAX_BROWSER_TEXT_CHARS
        assert r["total_chars"] == len(long_text)

    def test_skill_failure(self, stub_browser):
        stub_browser.set_response({"ok": False, "error": "selector not found"})
        r = lt.browser_extract_text(selector="#nope")
        assert "error" in r


# ── browser_get_page_info / list_tabs ──────────────────────────────────────

class TestBrowserPageInfo:
    def test_get_page_info(self, stub_browser):
        stub_browser.set_response({
            "url": "https://example.com", "title": "Example",
            "viewport": {"width": 1280, "height": 720}})
        r = lt.browser_get_page_info()
        assert r["url"] == "https://example.com"
        assert r["title"] == "Example"

    def test_list_tabs(self, stub_browser):
        stub_browser.set_response({"tabs": [
            {"id": 1, "title": "GitHub", "url": "https://github.com"},
            {"id": 2, "title": "Docs", "url": "https://docs.python.org"}]})
        r = lt.browser_list_tabs()
        assert len(r["tabs"]) == 2


# ── browser_find_elements ──────────────────────────────────────────────────

class TestBrowserFindElements:
    def test_success(self, stub_browser):
        stub_browser.set_response({"elements": [
            {"ref": "ref_1", "label": "search bar"},
            {"ref": "ref_2", "label": "submit button"}]})
        r = lt.browser_find_elements("search bar")
        assert len(r["elements"]) == 2

    def test_empty_query_rejected(self):
        r = lt.browser_find_elements("")
        assert "error" in r
        assert "empty" in r["error"]

    def test_whitespace_query_rejected(self):
        r = lt.browser_find_elements("   ")
        assert "error" in r


# ── Registry / describe / summarize ────────────────────────────────────────

@pytest.mark.parametrize("tool", [
    "browser_screenshot", "browser_extract_text",
    "browser_get_page_info", "browser_list_tabs", "browser_find_elements",
])
def test_browser_tool_in_registry(tool):
    assert tool in lt._TOOLS


@pytest.mark.parametrize("tool", [
    "browser_screenshot", "browser_extract_text",
    "browser_get_page_info", "browser_list_tabs", "browser_find_elements",
])
def test_browser_tools_are_not_write_tools(tool):
    assert lt.is_write_tool(tool) is False


def test_describe_lookup_browser_screenshot():
    s = lt.describe_lookup({"tool": "browser_screenshot", "args": {}})
    assert "browser_screenshot" in s


def test_describe_lookup_browser_extract_text():
    s = lt.describe_lookup({"tool": "browser_extract_text",
                            "args": {"selector": "main"}})
    assert "browser_extract_text" in s
    assert "main" in s


def test_describe_lookup_browser_find_elements():
    s = lt.describe_lookup({"tool": "browser_find_elements",
                            "args": {"query": "search bar"}})
    assert "search bar" in s


def test_summarize_result_screenshot():
    s = lt.summarize_result(
        {"tool": "browser_screenshot", "args": {}},
        {"image_data_url": "data:image/png;base64,xxx"},
    )
    assert "📸" in s
    assert "captured" in s


def test_summarize_result_extract_text():
    s = lt.summarize_result(
        {"tool": "browser_extract_text", "args": {}},
        {"text": "hello world", "total_chars": 11, "truncated": False},
    )
    assert "🌐" in s
    assert "11 chars" in s


def test_summarize_result_page_info():
    s = lt.summarize_result(
        {"tool": "browser_get_page_info", "args": {}},
        {"url": "https://x", "title": "Example Title"},
    )
    assert "Example Title" in s


def test_summarize_result_list_tabs():
    s = lt.summarize_result(
        {"tool": "browser_list_tabs", "args": {}},
        {"tabs": [{}, {}, {}]},
    )
    assert "🪟" in s
    assert "3 open tab" in s


def test_summarize_result_find_elements():
    s = lt.summarize_result(
        {"tool": "browser_find_elements", "args": {"query": "x"}},
        {"elements": [{}, {}]},
    )
    assert "🎯" in s
    assert "2 element" in s


def test_execute_dispatches_browser_tool(stub_browser):
    stub_browser.set_response({
        "url": "https://x.com", "title": "X", "viewport": {}})
    r = lt.execute("browser_get_page_info", {})
    assert r["url"] == "https://x.com"
