# src/skills/search_engines/__init__.py
"""Search engine base class and engine imports."""
from typing import List, Dict, Any, Optional


class SearchEngine:
    """Base class for all search engines."""
    name: str = "base"
    supports_news: bool = False

    def is_available(self) -> bool:
        """Return True if this engine can serve requests right now."""
        return False

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        """Return list of {"title", "url", "snippet", "date"}."""
        return []

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: Optional[str] = "w") -> List[Dict[str, Any]]:
        """News search. Only meaningful if supports_news is True."""
        return []
