# src/skills/search_engines/brave_engine.py
"""Brave Search API engine (free tier: 2000 queries/month)."""
import json
import os
import urllib.parse
import urllib.request
from typing import List, Dict, Any, Optional

from src.skills.search_engines import SearchEngine


class BraveEngine(SearchEngine):
    name = "brave"
    supports_news = True

    def __init__(self):
        self._api_key = os.getenv("BRAVE_API_KEY", "")

    def is_available(self) -> bool:
        return bool(self._api_key)

    def _request(self, url: str, label: str) -> dict:
        """Make an authenticated GET request to the Brave Search API."""
        req = urllib.request.Request(url, headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self._api_key,
        })
        try:
            resp = urllib.request.urlopen(req, timeout=10)
            return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[BraveEngine] {label} failed: {e}")
            return {}

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        params = {"q": query, "count": max_results}
        # Brave freshness: "pd" (past day), "pw" (past week), "pm" (past month), "py" (past year)
        if timelimit:
            fr_map = {"d": "pd", "w": "pw", "m": "pm", "y": "py"}
            params["freshness"] = fr_map.get(timelimit, timelimit)

        url = f"https://api.search.brave.com/res/v1/web/search?{urllib.parse.urlencode(params)}"
        data = self._request(url, f"web '{query[:50]}'")
        results = []
        for r in data.get("web", {}).get("results", [])[:max_results]:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("description", ""),
                "date": r.get("age", ""),
            })
        if results:
            print(f"[BraveEngine] web '{query[:50]}' -> {len(results)} results")
        return results

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: Optional[str] = "w") -> List[Dict[str, Any]]:
        params = {"q": query, "count": max_results}
        if timelimit:
            fr_map = {"d": "pd", "w": "pw", "m": "pm", "y": "py"}
            params["freshness"] = fr_map.get(timelimit, timelimit)

        url = f"https://api.search.brave.com/res/v1/news/search?{urllib.parse.urlencode(params)}"
        data = self._request(url, f"news '{query[:50]}'")
        results = []
        for r in data.get("results", [])[:max_results]:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("description", ""),
                "date": r.get("age", ""),
                "source": r.get("meta_url", {}).get("hostname", "") if isinstance(r.get("meta_url"), dict) else "",
            })
        if results:
            print(f"[BraveEngine] news '{query[:50]}' -> {len(results)} results")
        return results
