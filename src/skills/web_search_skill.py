# src/skills/web_search_skill.py
"""
WebSearchSkill — multi-engine web search orchestrator for Foci agents.

Queries all available engines in parallel, deduplicates by URL,
scores results by quality signals, and returns the best matches.

Engine priority (all queried in parallel; priority used for tiebreaks):
  1. SearXNG   — self-hosted meta-search (env: SEARXNG_URL)
  2. Brave     — Brave Search API (env: BRAVE_API_KEY)
  3. Google    — browser plugin + DOM parsing
  4. DuckDuckGo — duckduckgo_search library fallback
"""
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional

_instance: Optional["WebSearchSkill"] = None

# Engine priority for scoring tiebreaks (lower = higher priority)
_ENGINE_PRIORITY = {"searxng": 0, "brave": 1, "google": 2, "duckduckgo": 3}


class WebSearchSkill:
    """Multi-engine web search with deduplication and quality scoring."""

    def __init__(self):
        self._cache: dict = {}  # key -> (timestamp, results)
        self._cache_ttl = 300   # 5 minutes
        self._engines = self._init_engines()
        self._extractor = None  # lazy PageExtractor
        engine_names = [e.name for e in self._engines]
        print(f"[WebSearchSkill] Initialized with engines: {engine_names}")

    def _init_engines(self):
        from src.skills.search_engines.searxng_engine import SearXNGEngine
        from src.skills.search_engines.brave_engine import BraveEngine
        from src.skills.search_engines.google_engine import GoogleEngine
        from src.skills.search_engines.ddg_engine import DDGEngine
        return [SearXNGEngine(), BraveEngine(), GoogleEngine(), DDGEngine()]

    # ── Cache ───────────────────────────────────────────────────────

    def _cached(self, key: str):
        if key in self._cache:
            ts, results = self._cache[key]
            if time.time() - ts < self._cache_ttl:
                print(f"[WebSearchSkill] cache hit: '{key[:60]}'")
                return results
        return None

    # ── Multi-engine dispatch ───────────────────────────────────────

    def _query_engines(self, method: str, query: str, max_results: int,
                       **kwargs) -> List[Dict[str, Any]]:
        """Query all available engines in parallel, merge and deduplicate."""
        available = [e for e in self._engines if e.is_available()]
        if not available:
            print("[WebSearchSkill] No search engines available")
            return []

        # Only query engines that support news for news searches
        if method == "search_news":
            available = [e for e in available if e.supports_news]

        print(f"[WebSearchSkill] Querying {len(available)} engines: {[e.name for e in available]}")

        def _call(engine):
            try:
                fn = getattr(engine, method)
                return engine.name, fn(query, max_results=max_results, **kwargs)
            except Exception as e:
                print(f"[WebSearchSkill] {engine.name}.{method} failed: {e}")
                return engine.name, []

        all_results = []
        with ThreadPoolExecutor(max_workers=len(available)) as pool:
            futures = {pool.submit(_call, e): e for e in available}
            for future in as_completed(futures, timeout=15):
                try:
                    name, results = future.result()
                    for r in results:
                        r["_engine"] = name
                    all_results.extend(results)
                except Exception as e:
                    print(f"[WebSearchSkill] Engine future failed: {e}")

        deduped = self._deduplicate(all_results)
        scored = self._score_results(deduped)
        final = scored[:max_results]
        print(f"[WebSearchSkill] {method} '{query[:50]}' -> {len(all_results)} raw, {len(deduped)} deduped, returning {len(final)}")
        return final

    # ── Deduplication ───────────────────────────────────────────────

    @staticmethod
    def _normalize_url(url: str) -> str:
        """Normalize URL for dedup: strip scheme, www, trailing /, tracking params."""
        try:
            parsed = urllib.parse.urlparse(url.lower())
        except Exception:
            return url.lower().strip("/")
        host = parsed.netloc.replace("www.", "")
        path = parsed.path.rstrip("/")
        params = urllib.parse.parse_qs(parsed.query)
        # Strip common tracking params
        for k in list(params.keys()):
            if k.startswith("utm_") or k in ("ref", "source", "fbclid", "gclid", "sa", "ved", "usg"):
                del params[k]
        clean_query = urllib.parse.urlencode(params, doseq=True)
        return f"{host}{path}?{clean_query}" if clean_query else f"{host}{path}"

    def _deduplicate(self, results: List[Dict]) -> List[Dict]:
        """URL-based dedup, keeping the richer result and tracking engine sources."""
        seen: Dict[str, Dict] = {}
        for r in results:
            key = self._normalize_url(r.get("url", ""))
            if not key:
                continue
            engine = r.get("_engine", "unknown")
            if key not in seen:
                r["_engines"] = {engine}
                seen[key] = r
            else:
                existing = seen[key]
                existing["_engines"].add(engine)
                # Keep the longer snippet
                if len(r.get("snippet", "")) > len(existing.get("snippet", "")):
                    r["_engines"] = existing["_engines"]
                    seen[key] = r
        return list(seen.values())

    # ── Scoring ─────────────────────────────────────────────────────

    def _score_results(self, results: List[Dict]) -> List[Dict]:
        """Score and sort by quality signals."""
        for r in results:
            score = 0.0
            engines = r.get("_engines", set())

            # Multi-engine agreement (found by 2+ engines = higher trust)
            score += len(engines) * 10

            # Best engine priority bonus
            best_priority = min(_ENGINE_PRIORITY.get(e, 99) for e in engines) if engines else 99
            score += max(0, 10 - best_priority * 2)

            # Snippet informativeness
            score += min(len(r.get("snippet", "")) / 20, 10)

            # Title presence
            if r.get("title"):
                score += 5

            # Date presence (has recency signal)
            if r.get("date"):
                score += 3

            # Domain credibility
            url = r.get("url", "")
            if any(d in url for d in (".gov", ".edu", ".org", "reuters.", "apnews.", "nature.com", "arxiv.org")):
                score += 5

            r["_score"] = score

        results.sort(key=lambda r: r.get("_score", 0), reverse=True)

        # Clean internal fields
        for r in results:
            r.pop("_engine", None)
            r.pop("_engines", None)
            r.pop("_score", None)

        return results

    # ── Public API (unchanged signatures) ───────────────────────────

    def search(self, query: str, max_results: int = 5,
               timelimit: str = None, region: str = "wt-wt") -> List[Dict[str, Any]]:
        """Web search across all available engines."""
        cache_key = f"text:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        results = self._query_engines("search", query, max_results,
                                       timelimit=timelimit, region=region)
        if results:
            self._cache[cache_key] = (time.time(), results)
        return results

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: str = "w") -> List[Dict[str, Any]]:
        """News search across all available engines."""
        cache_key = f"news:{query}:{max_results}:{timelimit}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        results = self._query_engines("search_news", query, max_results,
                                       timelimit=timelimit)
        if results:
            self._cache[cache_key] = (time.time(), results)
        return results

    def extract_page(self, url: str) -> Optional[Dict[str, str]]:
        """Extract readable content from a URL.

        Returns {"title", "content", "excerpt"} or None.
        """
        cache_key = f"page:{url}"
        cached = self._cached(cache_key)
        if cached is not None:
            return cached

        if self._extractor is None:
            from src.skills.page_extractor import PageExtractor
            self._extractor = PageExtractor()

        result = self._extractor.extract(url)
        if result:
            self._cache[cache_key] = (time.time(), result)
        return result


def get_web_search_skill() -> WebSearchSkill:
    """Singleton accessor."""
    global _instance
    if _instance is None:
        _instance = WebSearchSkill()
    return _instance
