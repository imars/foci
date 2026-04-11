# src/skills/web_search_skill.py
"""
WebSearchSkill — real-time web search via DuckDuckGo.
Provides Tier 0 (live web) context to the Researcher agent.
"""
import time
from typing import List, Dict, Any, Optional

_instance: Optional["WebSearchSkill"] = None

class WebSearchSkill:
    """Lightweight wrapper around duckduckgo-search for real-time web queries."""

    def __init__(self):
        self._last_search_time = 0.0
        self._cache: dict = {}  # query -> (timestamp, results)
        self._cache_ttl = 300  # 5 minutes
        print("[WebSearchSkill] Initialized")

    def _rate_limit(self):
        elapsed = time.time() - self._last_search_time
        if elapsed < 1.5:
            time.sleep(1.5 - elapsed)

    def _cached(self, key: str) -> list | None:
        """Return cached results if fresh, else None."""
        if key in self._cache:
            ts, results = self._cache[key]
            if time.time() - ts < self._cache_ttl:
                print(f"[WebSearchSkill] cache hit: '{key[:50]}'")
                return results
        return None

    def _do_search(self, fn, label: str) -> list:
        """Execute fn() once. Fails fast on 403 (DuckDuckGo IP-level block)."""
        self._rate_limit()
        try:
            result = fn()
            self._last_search_time = time.time()
            return result
        except Exception as e:
            self._last_search_time = time.time()
            err_str = str(e).lower()
            if "403" in err_str or "ratelimit" in err_str:
                print(f"[WebSearchSkill] {label} blocked by DuckDuckGo — skipping")
            else:
                print(f"[WebSearchSkill] {label} failed: {type(e).__name__}: {e}")
            return []

    def search(
        self,
        query: str,
        max_results: int = 5,
        timelimit: str = None,
        region: str = "wt-wt",
    ) -> List[Dict[str, Any]]:
        """Search the web via DuckDuckGo text search.

        Returns list of dicts with keys: title, url, snippet, date.
        Returns [] on any failure (graceful degradation).
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            print("[WebSearchSkill] duckduckgo-search not installed — returning empty results")
            return []

        cache_key = f"text:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        def _do():
            ddgs = DDGS()
            return list(ddgs.text(query, max_results=max_results, timelimit=timelimit, region=region))

        raw = self._do_search(_do, f"text '{query[:50]}'")

        results = []
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", r.get("link", "")),
                "snippet": r.get("body", r.get("snippet", "")),
                "date": r.get("date", ""),
            })
        if results:
            self._cache[cache_key] = (time.time(), results)
        print(f"[WebSearchSkill] text '{query[:50]}' -> {len(results)} results")
        return results

    def search_news(
        self,
        query: str,
        max_results: int = 5,
        timelimit: str = "w",
    ) -> List[Dict[str, Any]]:
        """Search DuckDuckGo news — better for current events and announcements.

        Returns list of dicts with keys: title, url, snippet, date, source.
        Returns [] on any failure.
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []

        cache_key = f"news:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        def _do():
            ddgs = DDGS()
            return list(ddgs.news(query, max_results=max_results, timelimit=timelimit))

        raw = self._do_search(_do, f"news '{query[:50]}'")

        results = []
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", r.get("href", "")),
                "snippet": r.get("body", r.get("excerpt", "")),
                "date": r.get("date", ""),
                "source": r.get("source", ""),
            })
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
