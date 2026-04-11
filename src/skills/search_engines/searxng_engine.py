# src/skills/search_engines/searxng_engine.py
"""SearXNG self-hosted meta-search engine."""
import json
import os
import time
import urllib.parse
import urllib.request
from typing import List, Dict, Any, Optional

from src.skills.search_engines import SearchEngine

_HEALTH_CHECK_INTERVAL = 60  # seconds between availability checks


class SearXNGEngine(SearchEngine):
    name = "searxng"
    supports_news = True

    def __init__(self):
        self._base_url = os.getenv("SEARXNG_URL", "http://localhost:8888")
        self._available: Optional[bool] = None
        self._last_check = 0.0

    def is_available(self) -> bool:
        if self._available is not None and time.time() - self._last_check < _HEALTH_CHECK_INTERVAL:
            return self._available
        try:
            req = urllib.request.urlopen(f"{self._base_url}/healthz", timeout=3)
            self._available = req.status == 200
        except Exception:
            self._available = False
        self._last_check = time.time()
        return self._available

    def _query(self, query: str, max_results: int, categories: str,
               timelimit: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {
            "q": query,
            "format": "json",
            "categories": categories,
            "pageno": 1,
        }
        # SearXNG time_range: "day", "week", "month", "year"
        if timelimit:
            tr_map = {"d": "day", "w": "week", "m": "month", "y": "year"}
            params["time_range"] = tr_map.get(timelimit, timelimit)

        url = f"{self._base_url}/search?{urllib.parse.urlencode(params)}"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            resp = urllib.request.urlopen(req, timeout=10)
            data = json.loads(resp.read().decode("utf-8"))
            results = []
            for r in data.get("results", [])[:max_results]:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                    "date": r.get("publishedDate", ""),
                    "source": r.get("engine", ""),
                })
            print(f"[SearXNGEngine] {categories} '{query[:50]}' -> {len(results)} results")
            return results
        except Exception as e:
            print(f"[SearXNGEngine] {categories} search failed: {e}")
            return []

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        return self._query(query, max_results, "general", timelimit)

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: Optional[str] = "w") -> List[Dict[str, Any]]:
        return self._query(query, max_results, "news", timelimit)
