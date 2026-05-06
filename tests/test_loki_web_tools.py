"""Tests for Phase 3 web tools (web_search, web_fetch).

These tools wrap WebSearchSkill so the L1 planner can do shallow web
lookups inline without dispatching the researcher agent. The skill
itself is well-tested elsewhere; here we cover the lookup-tool wiring:
input validation, result shape, registry membership, describe_lookup +
summarize_result coverage.

The skill is monkeypatched per-test so we don't hit real engines.
"""
import pytest

import src.api.loki_tools as lt


# ── Skill stubs ────────────────────────────────────────────────────────────

class _StubSkill:
    """Mimics WebSearchSkill's public surface (search + extract_page)."""
    def __init__(self, search_results=None, page=None, raises=None):
        self._search_results = search_results or []
        self._page = page
        self._raises = raises

    def search(self, query, max_results=5, timelimit=None, region="wt-wt"):
        if self._raises:
            raise self._raises
        return self._search_results[:max_results]

    def extract_page(self, url):
        if self._raises:
            raise self._raises
        return self._page


@pytest.fixture
def stub_skill(monkeypatch):
    """Return a setter that swaps in a custom stub skill."""
    def _set(stub):
        import src.skills.web_search_skill as ws
        monkeypatch.setattr(ws, "_instance", stub)
    return _set


# ── web_search ─────────────────────────────────────────────────────────────

class TestWebSearch:
    def test_returns_results_with_expected_shape(self, stub_skill):
        stub_skill(_StubSkill(search_results=[
            {"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com",
             "snippet": "Modern web framework"},
            {"title": "GitHub", "url": "https://github.com/tiangolo/fastapi",
             "snippet": "FastAPI source"},
        ]))
        r = lt.web_search("FastAPI")
        assert r["query"] == "FastAPI"
        assert r["count"] == 2
        assert len(r["results"]) == 2
        first = r["results"][0]
        assert set(first.keys()) == {"title", "url", "snippet"}
        assert first["url"] == "https://fastapi.tiangolo.com"

    def test_max_results_capped(self, stub_skill):
        many = [{"title": f"r{i}", "url": f"https://x/{i}", "snippet": ""}
                for i in range(20)]
        stub_skill(_StubSkill(search_results=many))
        # Cap honored by the skill (it slices to max_results); Loki tool
        # also enforces MAX_WEB_SEARCH_RESULTS as an upper bound.
        r = lt.web_search("test", max_results=999)
        assert r["count"] <= lt.MAX_WEB_SEARCH_RESULTS

    def test_empty_query_rejected(self):
        r = lt.web_search("")
        assert "error" in r
        assert "empty" in r["error"]

    def test_whitespace_query_rejected(self):
        r = lt.web_search("   ")
        assert "error" in r

    def test_skill_exception_returns_error_dict(self, stub_skill):
        stub_skill(_StubSkill(raises=RuntimeError("network down")))
        r = lt.web_search("anything")
        assert "error" in r
        assert "network down" in r["error"]

    def test_long_fields_truncated(self, stub_skill):
        stub_skill(_StubSkill(search_results=[
            {"title": "T" * 500, "url": "https://x", "snippet": "S" * 800},
        ]))
        r = lt.web_search("test")
        assert len(r["results"][0]["title"]) <= 200
        assert len(r["results"][0]["snippet"]) <= 400


# ── web_fetch ──────────────────────────────────────────────────────────────

class TestWebFetch:
    def test_extracts_page(self, stub_skill):
        stub_skill(_StubSkill(page={
            "title": "Asyncio Docs",
            "content": "asyncio is a library to write concurrent code"}))
        r = lt.web_fetch("https://docs.python.org/3/library/asyncio.html")
        assert r["url"] == "https://docs.python.org/3/library/asyncio.html"
        assert r["title"] == "Asyncio Docs"
        assert "concurrent" in r["content"]
        assert r["truncated"] is False

    def test_invalid_scheme_rejected(self):
        r = lt.web_fetch("file:///etc/passwd")
        assert "error" in r
        assert "http" in r["error"]

    def test_empty_url_rejected(self):
        r = lt.web_fetch("")
        assert "error" in r

    def test_extraction_failure_returns_error(self, stub_skill):
        stub_skill(_StubSkill(page=None))
        r = lt.web_fetch("https://example.com")
        assert "error" in r
        assert "could not extract" in r["error"]

    def test_truncation_flagged(self, stub_skill):
        long_content = "x" * (lt.MAX_WEB_FETCH_CHARS + 1000)
        stub_skill(_StubSkill(page={"title": "Big", "content": long_content}))
        r = lt.web_fetch("https://example.com")
        assert r["truncated"] is True
        assert len(r["content"]) == lt.MAX_WEB_FETCH_CHARS


# ── Registry + describe + summarize ────────────────────────────────────────

def test_web_search_in_tools_registry():
    assert "web_search" in lt._TOOLS
    assert "web_fetch" in lt._TOOLS


def test_web_tools_are_not_write_tools():
    """Sanity: web tools must NOT be in _WRITE_TOOLS — they're read-only
    external lookups, not file mutations."""
    assert lt.is_write_tool("web_search") is False
    assert lt.is_write_tool("web_fetch") is False


def test_describe_lookup_web_search():
    s = lt.describe_lookup({"tool": "web_search",
                            "args": {"query": "FastAPI"}})
    assert "web_search" in s
    assert "FastAPI" in s


def test_describe_lookup_web_fetch():
    s = lt.describe_lookup({"tool": "web_fetch",
                            "args": {"url": "https://example.com"}})
    assert "web_fetch" in s
    assert "https://example.com" in s


def test_summarize_result_web_search():
    s = lt.summarize_result(
        {"tool": "web_search", "args": {"query": "x"}},
        {"query": "x", "results": [{}, {}, {}], "count": 3},
    )
    assert "🌐" in s
    assert "3 result" in s


def test_summarize_result_web_fetch():
    s = lt.summarize_result(
        {"tool": "web_fetch", "args": {"url": "https://example.com"}},
        {"url": "https://example.com", "title": "Example",
         "content": "x" * 1500, "truncated": False},
    )
    assert "🌐" in s
    assert "Example" in s
    assert "1500" in s


def test_execute_dispatches_web_search(stub_skill):
    stub_skill(_StubSkill(search_results=[
        {"title": "T", "url": "https://x", "snippet": "s"}]))
    r = lt.execute("web_search", {"query": "test"})
    assert r["count"] == 1


def test_execute_dispatches_web_fetch(stub_skill):
    stub_skill(_StubSkill(page={"title": "T", "content": "body"}))
    r = lt.execute("web_fetch", {"url": "https://example.com"})
    assert r["title"] == "T"
