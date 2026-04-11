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
        print("[WebSearchSkill] Initialized")

    def _rate_limit(self):
        elapsed = time.time() - self._last_search_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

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

        self._rate_limit()

        try:
            ddgs = DDGS()
            raw = ddgs.text(query, max_results=max_results, timelimit=timelimit, region=region)
            self._last_search_time = time.time()

            results = []
            for r in raw:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", r.get("link", "")),
                    "snippet": r.get("body", r.get("snippet", "")),
                    "date": r.get("date", ""),
                })
            print(f"[WebSearchSkill] text '{query[:50]}' -> {len(results)} results")
            return results

        except Exception as e:
            print(f"[WebSearchSkill] Text search failed: {type(e).__name__}: {e}")
            self._last_search_time = time.time()
            return []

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

        self._rate_limit()

        try:
            ddgs = DDGS()
            raw = ddgs.news(query, max_results=max_results, timelimit=timelimit)
            self._last_search_time = time.time()

            results = []
            for r in raw:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", r.get("href", "")),
                    "snippet": r.get("body", r.get("excerpt", "")),
                    "date": r.get("date", ""),
                    "source": r.get("source", ""),
                })
            print(f"[WebSearchSkill] news '{query[:50]}' -> {len(results)} results")
            return results

        except Exception as e:
            print(f"[WebSearchSkill] News search failed: {type(e).__name__}: {e}")
            self._last_search_time = time.time()
            return []


def get_web_search_skill() -> WebSearchSkill:
    """Singleton accessor."""
    global _instance
    if _instance is None:
        _instance = WebSearchSkill()
    return _instance
