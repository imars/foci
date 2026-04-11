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

    def search(
        self,
        query: str,
        max_results: int = 5,
        timelimit: str = None,
        region: str = "wt-wt",
    ) -> List[Dict[str, Any]]:
        """Search the web via DuckDuckGo.

        Args:
            query: Search query string.
            max_results: Maximum number of results to return.
            timelimit: Time filter — "d" (day), "w" (week), "m" (month), or None (default).
            region: Region code, "wt-wt" for worldwide.

        Returns:
            List of dicts with keys: title, url, snippet, date.
            Returns [] on any failure (graceful degradation).
        """
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            print("[WebSearchSkill] duckduckgo-search not installed — returning empty results")
            return []

        # Rate-limit: at least 1 second between searches
        elapsed = time.time() - self._last_search_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

        try:
            ddgs = DDGS()
            raw = ddgs.text(
                query,
                max_results=max_results,
                timelimit=timelimit,
                region=region,
            )
            self._last_search_time = time.time()

            results = []
            for r in raw:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", r.get("link", "")),
                    "snippet": r.get("body", r.get("snippet", "")),
                    "date": r.get("date", ""),
                })
            print(f"[WebSearchSkill] '{query[:50]}' -> {len(results)} results")
            return results

        except Exception as e:
            print(f"[WebSearchSkill] Search failed: {type(e).__name__}: {e}")
            self._last_search_time = time.time()
            return []


def get_web_search_skill() -> WebSearchSkill:
    """Singleton accessor."""
    global _instance
    if _instance is None:
        _instance = WebSearchSkill()
    return _instance
