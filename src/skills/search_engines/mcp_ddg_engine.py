# src/skills/search_engines/mcp_ddg_engine.py
"""
MCP-based DuckDuckGo search engine for the WebSearchSkill orchestrator.

Delegates to a DuckDuckGo MCP server (e.g. duckduckgo-mcp-server via uvx).
Falls back gracefully if the MCP server is unavailable — returns [].
"""
import json
import logging
import re
from typing import Any, Dict, List, Optional

from src.skills.search_engines import SearchEngine

logger = logging.getLogger(__name__)

# Server name matching config/mcp_servers.yaml
_SERVER_NAME = "ddg-search"


class MCPDDGEngine(SearchEngine):
    name = "mcp_duckduckgo"
    supports_news = False

    def __init__(self):
        self._available: Optional[bool] = None
        self._client = None

    def _get_client(self):
        if self._client is None:
            from src.skills.mcp_client import get_mcp_client
            self._client = get_mcp_client()
        return self._client

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            client = self._get_client()
            if _SERVER_NAME not in client.server_names:
                self._available = False
                return False
            tools = client.list_tools(_SERVER_NAME)
            self._available = any(t["name"] == "search" for t in tools)
        except Exception as e:
            logger.debug(f"[MCPDDGEngine] not available: {e}")
            self._available = False
        return self._available

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        if not self.is_available():
            return []
        try:
            client = self._get_client()
            args = {"query": query, "max_results": max_results}
            if region and region != "wt-wt":
                args["region"] = region
            raw = client.call_tool(_SERVER_NAME, "search", args, timeout=15)
            return self._parse_results(raw, max_results)
        except Exception as e:
            logger.warning(f"[MCPDDGEngine] search failed: {e}")
            # Reset availability so next call retries the connection
            self._available = None
            return []

    def _parse_results(self, raw: Any, max_results: int) -> List[Dict[str, Any]]:
        """Normalize MCP tool output to [{"title", "url", "snippet", "date"}]."""
        if not raw:
            return []

        text = str(raw)

        # Try JSON array first (some MCP servers return structured data)
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return self._normalize_list(data, max_results)
        except (json.JSONDecodeError, TypeError):
            pass

        # Parse formatted text output (title + URL + snippet blocks)
        return self._parse_text_results(text, max_results)

    def _normalize_list(self, items: list, max_results: int) -> List[Dict[str, Any]]:
        results = []
        for item in items[:max_results]:
            if not isinstance(item, dict):
                continue
            entry = {
                "title": item.get("title", ""),
                "url": item.get("url", item.get("href", item.get("link", ""))),
                "snippet": item.get("snippet", item.get("body", item.get("description", ""))),
                "date": item.get("date", None),
            }
            if entry["url"]:
                results.append(entry)
        return results

    def _parse_text_results(self, text: str, max_results: int) -> List[Dict[str, Any]]:
        """Parse numbered or block-formatted text results from the MCP server."""
        results = []

        # Pattern: numbered results with Title, URL, Description lines
        # e.g. "1. Title\n   URL: https://...\n   Description: ..."
        blocks = re.split(r'\n(?=\d+\.\s)', text.strip())
        for block in blocks:
            if not block.strip():
                continue
            title = ""
            url = ""
            snippet = ""

            lines = block.strip().split("\n")
            for line in lines:
                line = line.strip()
                # Title line (numbered)
                if re.match(r'^\d+\.\s', line) and not title:
                    title = re.sub(r'^\d+\.\s*', '', line).strip()
                elif line.lower().startswith("url:"):
                    url = line.split(":", 1)[1].strip() if ":" in line else ""
                elif line.lower().startswith("description:") or line.lower().startswith("snippet:"):
                    snippet = line.split(":", 1)[1].strip() if ":" in line else ""
                elif line.startswith("http"):
                    url = line.strip()
                elif not snippet and len(line) > 20:
                    snippet = line

            if url:
                results.append({
                    "title": title or "(no title)",
                    "url": url,
                    "snippet": snippet,
                    "date": None,
                })
            if len(results) >= max_results:
                break

        # Fallback: extract any URLs from the text
        if not results:
            urls = re.findall(r'https?://[^\s<>"\')\]]+', text)
            for u in urls[:max_results]:
                results.append({
                    "title": "",
                    "url": u,
                    "snippet": "",
                    "date": None,
                })

        return results
