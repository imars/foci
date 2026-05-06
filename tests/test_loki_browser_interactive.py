"""Tests for Phase 7b interactive browser tools.

Same validate-only pattern as Phase 1b's write tools:
  * Tool functions in _BROWSER_INTERACTIVE_TOOLS validate without
    touching the browser
  * apply_browser_action() does the actual navigation/click/type/scroll
  * Registry membership: in _BROWSER_INTERACTIVE_TOOLS, NOT in _TOOLS
    or _WRITE_TOOLS
  * is_browser_interactive() correctly identifies them
  * Plus the read-only browser_extract_html (Phase 7b included it)
"""
import pytest

import src.api.loki_tools as lt


# ── Validate (no browser calls) ────────────────────────────────────────────

class TestNavigateValidate:
    def test_success(self):
        r = lt.execute("browser_navigate", {"url": "https://example.com"})
        assert r["status"] == "validated"
        assert "example.com" in r["preview"]
        assert r["url"] == "https://example.com"

    def test_invalid_scheme(self):
        r = lt.execute("browser_navigate", {"url": "file:///etc/passwd"})
        assert "error" in r
        assert "http" in r["error"]

    def test_missing_url(self):
        r = lt.execute("browser_navigate", {})
        assert "error" in r

    def test_with_tab_id(self):
        r = lt.execute("browser_navigate", {
            "url": "https://example.com", "tab_id": 5})
        assert "(tab 5)" in r["preview"]


class TestClickValidate:
    def test_success(self):
        r = lt.execute("browser_click", {"selector": "#submit"})
        assert r["status"] == "validated"
        assert "#submit" in r["preview"]
        assert r["selector"] == "#submit"

    def test_missing_selector(self):
        r = lt.execute("browser_click", {})
        assert "error" in r

    def test_whitespace_selector(self):
        r = lt.execute("browser_click", {"selector": "   "})
        assert "error" in r


class TestTypeTextValidate:
    def test_success(self):
        r = lt.execute("browser_type_text",
                       {"selector": "#q", "text": "hello"})
        assert r["status"] == "validated"
        assert "#q" in r["preview"]
        assert "hello" in r["preview"]

    def test_long_text_truncated_in_preview(self):
        long_text = "x" * 200
        r = lt.execute("browser_type_text",
                       {"selector": "#q", "text": long_text})
        # Preview truncates to keep the confirmation readable.
        assert "..." in r["preview"]
        # Stored text is the full original — we apply what we validated.
        assert r["text"] == long_text

    def test_missing_text(self):
        r = lt.execute("browser_type_text", {"selector": "#q"})
        assert "error" in r


class TestScrollValidate:
    def test_success(self):
        r = lt.execute("browser_scroll",
                       {"direction": "down", "amount": 600})
        assert r["status"] == "validated"
        assert r["direction"] == "down"
        assert r["amount"] == 600

    def test_invalid_direction(self):
        r = lt.execute("browser_scroll", {"direction": "diagonal"})
        assert "error" in r

    def test_amount_clamped_low(self):
        r = lt.execute("browser_scroll", {"direction": "up", "amount": 1})
        assert r["amount"] >= 50  # clamped

    def test_amount_clamped_high(self):
        r = lt.execute("browser_scroll", {"direction": "up", "amount": 99999})
        assert r["amount"] <= 5000  # clamped

    def test_invalid_amount_type(self):
        r = lt.execute("browser_scroll",
                       {"direction": "down", "amount": "lots"})
        assert "error" in r


# ── apply_browser_action (would-be browser calls) ──────────────────────────

class _StubSkill:
    """Captures the call made through the skill so we can verify
    apply_browser_action delegates correctly."""
    def __init__(self):
        self.calls = []

    def navigate(self, url=None, tab_id=None):
        self.calls.append(("navigate", {"url": url, "tab_id": tab_id}))
        return {"ok": True, "url": url}

    def click(self, selector=None, tab_id=None):
        self.calls.append(("click", {"selector": selector, "tab_id": tab_id}))
        return {"ok": True}

    def type_text(self, selector=None, text=None, tab_id=None):
        self.calls.append(("type_text", {
            "selector": selector, "text": text, "tab_id": tab_id}))
        return {"ok": True}

    def scroll(self, direction=None, amount=None, tab_id=None):
        self.calls.append(("scroll", {
            "direction": direction, "amount": amount, "tab_id": tab_id}))
        return {"ok": True}


@pytest.fixture
def stub_skill(monkeypatch):
    stub = _StubSkill()
    monkeypatch.setattr(lt, "_browser_skill", lambda: stub)
    return stub


class TestApplyBrowserAction:
    def test_apply_navigate(self, stub_skill):
        r = lt.apply_browser_action("browser_navigate", {
            "url": "https://example.com"})
        assert "error" not in r
        assert stub_skill.calls[0] == (
            "navigate", {"url": "https://example.com", "tab_id": None})

    def test_apply_click(self, stub_skill):
        r = lt.apply_browser_action("browser_click", {"selector": "#x"})
        assert "error" not in r
        assert stub_skill.calls[0][0] == "click"

    def test_apply_type_text(self, stub_skill):
        r = lt.apply_browser_action("browser_type_text", {
            "selector": "#q", "text": "search query"})
        assert "error" not in r
        assert stub_skill.calls[0][1]["text"] == "search query"

    def test_apply_scroll(self, stub_skill):
        r = lt.apply_browser_action("browser_scroll", {
            "direction": "down", "amount": 500})
        assert "error" not in r

    def test_apply_unknown_tool(self, stub_skill):
        r = lt.apply_browser_action("browser_teleport", {})
        assert "error" in r


# ── Registry / discriminators ──────────────────────────────────────────────

INTERACTIVE_TOOLS = (
    "browser_navigate", "browser_click",
    "browser_type_text", "browser_scroll",
)


@pytest.mark.parametrize("tool", INTERACTIVE_TOOLS)
def test_interactive_in_registry(tool):
    assert tool in lt._BROWSER_INTERACTIVE_TOOLS
    # And NOT in the read-only set
    assert tool not in lt._TOOLS
    assert tool not in lt._WRITE_TOOLS


@pytest.mark.parametrize("tool", INTERACTIVE_TOOLS)
def test_is_browser_interactive_true(tool):
    assert lt.is_browser_interactive(tool) is True


@pytest.mark.parametrize("tool", [
    "read_file", "grep", "browser_screenshot", "browser_extract_text",
    "patch_file", "write_file",
])
def test_non_interactive_tools_return_false(tool):
    assert lt.is_browser_interactive(tool) is False


def test_validate_does_not_touch_browser(stub_skill):
    """The validate functions must NOT make any skill calls. Stub
    records every call; if validate touched it, calls would be non-empty."""
    lt.execute("browser_navigate", {"url": "https://example.com"})
    lt.execute("browser_click", {"selector": "#x"})
    lt.execute("browser_type_text", {"selector": "#q", "text": "x"})
    lt.execute("browser_scroll", {"direction": "up"})
    assert stub_skill.calls == [], (
        f"validate must not touch browser, got: {stub_skill.calls}")


# ── extract_html (read-only) ───────────────────────────────────────────────

class TestExtractHtml:
    def test_in_read_only_registry(self):
        assert "browser_extract_html" in lt._TOOLS
        assert "browser_extract_html" not in lt._BROWSER_INTERACTIVE_TOOLS

    def test_extract_html_works(self, monkeypatch):
        class _Skill:
            def extract_html(self, selector=None, tab_id=None):
                return {"html": "<p>hello</p>"}
        monkeypatch.setattr(lt, "_browser_skill", lambda: _Skill())
        r = lt.browser_extract_html()
        assert r["html"] == "<p>hello</p>"

    def test_extract_html_truncates(self, monkeypatch):
        big = "<p>" + "x" * (lt.MAX_BROWSER_TEXT_CHARS + 1000) + "</p>"
        class _Skill:
            def extract_html(self, selector=None, tab_id=None):
                return {"html": big}
        monkeypatch.setattr(lt, "_browser_skill", lambda: _Skill())
        r = lt.browser_extract_html()
        assert r["truncated"] is True
        assert len(r["html"]) == lt.MAX_BROWSER_TEXT_CHARS


# ── Describe + summarize ──────────────────────────────────────────────────

@pytest.mark.parametrize("tool,args,expected_substr", [
    ("browser_navigate", {"url": "https://x.com"}, "https://x.com"),
    ("browser_click", {"selector": "#s"}, "#s"),
    ("browser_type_text", {"selector": "#q", "text": "hi"}, "#q"),
    ("browser_scroll", {"direction": "up", "amount": 200}, "up"),
])
def test_describe_lookup_interactive(tool, args, expected_substr):
    s = lt.describe_lookup({"tool": tool, "args": args})
    assert tool in s
    assert expected_substr in s


@pytest.mark.parametrize("tool", INTERACTIVE_TOOLS)
def test_summarize_validated_action(tool):
    s = lt.summarize_result(
        {"tool": tool, "args": {}},
        {"status": "validated", "preview": "test preview"},
    )
    assert "🖱️" in s
    assert "test preview" in s


# ── LokiActionPlan field ───────────────────────────────────────────────────

def test_proposed_browser_actions_field_default():
    from src.api.loki_planner import LokiActionPlan
    p = LokiActionPlan()
    assert p.proposed_browser_actions == []
