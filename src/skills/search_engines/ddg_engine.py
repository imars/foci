# src/skills/search_engines/ddg_engine.py
"""DuckDuckGo search engine via ddgs (or legacy duckduckgo_search) library."""
import time
from typing import List, Dict, Any, Optional

from src.skills.search_engines import SearchEngine


def _import_ddgs():
    """Import DDGS from ddgs (new) or duckduckgo_search (legacy)."""
    try:
        from ddgs import DDGS
        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS
        return DDGS


class DDGEngine(SearchEngine):
    name = "duckduckgo"
    supports_news = True

    def __init__(self):
        self._last_search_time = 0.0
        self._available: Optional[bool] = None
        self._DDGS = None

    def _rate_limit(self):
        elapsed = time.time() - self._last_search_time
        if elapsed < 1.5:
            time.sleep(1.5 - elapsed)

    def is_available(self) -> bool:
        if self._available is None:
            try:
                self._DDGS = _import_ddgs()
                self._available = True
            except ImportError:
                self._available = False
        return self._available

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        if not self.is_available():
            return []
        self._rate_limit()
        try:
            raw = list(self._DDGS().text(query, max_results=max_results,
                                          timelimit=timelimit, region=region))
            self._last_search_time = time.time()
            return [{"title": r.get("title", ""),
                     "url": r.get("href", r.get("link", "")),
                     "snippet": r.get("body", r.get("snippet", "")),
                     "date": r.get("date", "")} for r in raw]
        except Exception as e:
            self._last_search_time = time.time()
            print(f"[DDGEngine] text search failed: {e}")
            return []

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: Optional[str] = "w") -> List[Dict[str, Any]]:
        if not self.is_available():
            return []
        self._rate_limit()
        try:
            raw = list(self._DDGS().news(query, max_results=max_results, timelimit=timelimit))
            self._last_search_time = time.time()
            return [{"title": r.get("title", ""),
                     "url": r.get("url", r.get("href", "")),
                     "snippet": r.get("body", r.get("excerpt", "")),
                     "date": r.get("date", ""),
                     "source": r.get("source", "")} for r in raw]
        except Exception as e:
            self._last_search_time = time.time()
            print(f"[DDGEngine] news search failed: {e}")
            return []
