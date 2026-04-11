# src/skills/web_search_skill.py
"""
WebSearchSkill — real-time web search for Foci agents.

Search priority:
  1. Browser plugin → Google Search (best results, no API key, no rate limits)
  2. DuckDuckGo API fallback (if browser not connected)
"""
import re
import time
import urllib.parse
from typing import List, Dict, Any, Optional

_instance: Optional["WebSearchSkill"] = None


class WebSearchSkill:
    """Web search via browser plugin (Google) with DuckDuckGo fallback."""

    def __init__(self):
        self._last_search_time = 0.0
        self._cache: dict = {}  # key -> (timestamp, results)
        self._cache_ttl = 300  # 5 minutes
        self._browser = None  # lazy-loaded
        self._browser_available: Optional[bool] = None  # None = untested
        print("[WebSearchSkill] Initialized")

    def _get_browser(self):
        """Lazy-load browser skill, test connection once."""
        if self._browser_available is False:
            return None
        if self._browser is None:
            try:
                from src.skills.browser_skill import get_browser_skill
                self._browser = get_browser_skill()
                self._browser.ping()
                self._browser_available = True
                print("[WebSearchSkill] Browser plugin connected — using Google Search")
            except Exception as e:
                self._browser_available = False
                self._browser = None
                print(f"[WebSearchSkill] Browser plugin not available ({e}) — will use DuckDuckGo")
        return self._browser

    def _rate_limit(self):
        elapsed = time.time() - self._last_search_time
        if elapsed < 1.5:
            time.sleep(1.5 - elapsed)

    def _cached(self, key: str) -> list | None:
        if key in self._cache:
            ts, results = self._cache[key]
            if time.time() - ts < self._cache_ttl:
                print(f"[WebSearchSkill] cache hit: '{key[:50]}'")
                return results
        return None

    # ── Browser-based Google Search ──────────────────────────────────

    def _google_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Search Google via the browser plugin. Returns parsed results."""
        browser = self._get_browser()
        if not browser:
            return []

        try:
            encoded = urllib.parse.quote_plus(query)
            url = f"https://www.google.com/search?q={encoded}&num={max_results + 5}"
            browser.navigate(url)
            time.sleep(2)  # let page load

            # Extract search results via JS
            resp = browser.eval_js("""
                (function() {
                    var results = [];
                    document.querySelectorAll('div.g, div[data-hveid]').forEach(function(el) {
                        var a = el.querySelector('a[href^="http"]');
                        var title = el.querySelector('h3');
                        var snippet = el.querySelector('[data-sncf], .VwiC3b, [style*="-webkit-line-clamp"]');
                        if (a && title) {
                            results.push({
                                title: title.innerText || '',
                                url: a.href || '',
                                snippet: snippet ? snippet.innerText : ''
                            });
                        }
                    });
                    return JSON.stringify(results.slice(0, """ + str(max_results) + """));
                })()
            """)

            if resp.get("ok") and resp.get("result"):
                raw = resp["result"]
                if isinstance(raw, str):
                    import json
                    raw = json.loads(raw)
                results = []
                for r in raw:
                    if r.get("url") and r.get("title"):
                        results.append({
                            "title": r["title"],
                            "url": r["url"],
                            "snippet": r.get("snippet", ""),
                            "date": "",
                        })
                print(f"[WebSearchSkill] Google '{query[:50]}' -> {len(results)} results")
                return results

        except Exception as e:
            print(f"[WebSearchSkill] Google search failed: {type(e).__name__}: {e}")
            # Mark browser as unavailable for this session so we fall back
            self._browser_available = False

        return []

    def _google_news_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Search Google News via the browser plugin."""
        browser = self._get_browser()
        if not browser:
            return []

        try:
            encoded = urllib.parse.quote_plus(query)
            url = f"https://www.google.com/search?q={encoded}&tbm=nws&num={max_results + 5}"
            browser.navigate(url)
            time.sleep(2)

            resp = browser.eval_js("""
                (function() {
                    var results = [];
                    document.querySelectorAll('div.SoaBEf, div[data-hveid]').forEach(function(el) {
                        var a = el.querySelector('a[href^="http"]');
                        var title = el.querySelector('[role="heading"], .mCBkyc, .n0jPhd');
                        var snippet = el.querySelector('.GI74Re, .Y3v8qd, .st');
                        var source = el.querySelector('.NUnG9d span, .CEMjEf span');
                        var date = el.querySelector('.OSrXXb span, .WG9SHc span, time');
                        if (a && title) {
                            results.push({
                                title: title.innerText || '',
                                url: a.href || '',
                                snippet: snippet ? snippet.innerText : '',
                                source: source ? source.innerText : '',
                                date: date ? date.innerText : ''
                            });
                        }
                    });
                    return JSON.stringify(results.slice(0, """ + str(max_results) + """));
                })()
            """)

            if resp.get("ok") and resp.get("result"):
                raw = resp["result"]
                if isinstance(raw, str):
                    import json
                    raw = json.loads(raw)
                results = []
                for r in raw:
                    if r.get("url") and r.get("title"):
                        results.append({
                            "title": r["title"],
                            "url": r["url"],
                            "snippet": r.get("snippet", ""),
                            "date": r.get("date", ""),
                            "source": r.get("source", ""),
                        })
                print(f"[WebSearchSkill] Google News '{query[:50]}' -> {len(results)} results")
                return results

        except Exception as e:
            print(f"[WebSearchSkill] Google News failed: {type(e).__name__}: {e}")
            self._browser_available = False

        return []

    # ── DuckDuckGo Fallback ──────────────────────────────────────────

    def _ddg_search(self, query: str, max_results: int = 5,
                    timelimit: str = None, region: str = "wt-wt") -> List[Dict[str, Any]]:
        """DuckDuckGo text search fallback."""
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []

        self._rate_limit()
        try:
            ddgs = DDGS()
            raw = list(ddgs.text(query, max_results=max_results, timelimit=timelimit, region=region))
            self._last_search_time = time.time()
            return [{"title": r.get("title", ""),
                     "url": r.get("href", r.get("link", "")),
                     "snippet": r.get("body", r.get("snippet", "")),
                     "date": r.get("date", "")} for r in raw]
        except Exception as e:
            self._last_search_time = time.time()
            print(f"[WebSearchSkill] DDG text failed: {e}")
            return []

    def _ddg_news(self, query: str, max_results: int = 5,
                  timelimit: str = "w") -> List[Dict[str, Any]]:
        """DuckDuckGo news search fallback."""
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []

        self._rate_limit()
        try:
            ddgs = DDGS()
            raw = list(ddgs.news(query, max_results=max_results, timelimit=timelimit))
            self._last_search_time = time.time()
            return [{"title": r.get("title", ""),
                     "url": r.get("url", r.get("href", "")),
                     "snippet": r.get("body", r.get("excerpt", "")),
                     "date": r.get("date", ""),
                     "source": r.get("source", "")} for r in raw]
        except Exception as e:
            self._last_search_time = time.time()
            print(f"[WebSearchSkill] DDG news failed: {e}")
            return []

    # ── Public API (browser first, DDG fallback) ─────────────────────

    def search(self, query: str, max_results: int = 5,
               timelimit: str = None, region: str = "wt-wt") -> List[Dict[str, Any]]:
        """Web search. Tries browser plugin (Google) first, falls back to DuckDuckGo."""
        cache_key = f"text:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        results = self._google_search(query, max_results)
        if not results:
            results = self._ddg_search(query, max_results, timelimit, region)

        if results:
            self._cache[cache_key] = (time.time(), results)
        print(f"[WebSearchSkill] search '{query[:50]}' -> {len(results)} results")
        return results

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: str = "w") -> List[Dict[str, Any]]:
        """News search. Tries browser plugin (Google News) first, falls back to DuckDuckGo."""
        cache_key = f"news:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        results = self._google_news_search(query, max_results)
        if not results:
            results = self._ddg_news(query, max_results, timelimit)

        if results:
            self._cache[cache_key] = (time.time(), results)
        print(f"[WebSearchSkill] news '{query[:50]}' -> {len(results)} results")
        return results


def get_web_search_skill() -> WebSearchSkill:
    """Singleton accessor."""
    global _instance
    if _instance is None:
        _instance = WebSearchSkill()
    return _instance
