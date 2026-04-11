# src/skills/search_engines/google_engine.py
"""Browser-based Google Search engine with resilient browser retry."""
import json
import time
import urllib.parse
from typing import List, Dict, Any, Optional

from src.skills.search_engines import SearchEngine

_BROWSER_RETRY_INTERVAL = 30  # seconds before retrying browser connection


class GoogleEngine(SearchEngine):
    name = "google"
    supports_news = True

    def __init__(self):
        self._browser = None
        self._browser_available: Optional[bool] = None
        self._browser_last_check = 0.0

    def _get_browser(self):
        """Lazy-load browser skill with resilient retry (30s cooldown)."""
        if self._browser_available is False:
            if time.time() - self._browser_last_check < _BROWSER_RETRY_INTERVAL:
                return None
            # Retry period elapsed
            self._browser_available = None

        if self._browser_available is None:
            try:
                from src.skills.browser_skill import get_browser_skill
                self._browser = get_browser_skill()
                self._browser.ping()
                self._browser_available = True
                self._browser_last_check = time.time()
                print("[GoogleEngine] Browser plugin connected")
            except Exception as e:
                self._browser_available = False
                self._browser_last_check = time.time()
                self._browser = None
                print(f"[GoogleEngine] Browser not available ({e}), retry in {_BROWSER_RETRY_INTERVAL}s")
        return self._browser

    def is_available(self) -> bool:
        return self._get_browser() is not None

    def _find_safe_tab(self, browser) -> int | None:
        """Find a tab where eval_js won't be blocked by CSP.

        Prefers localhost tabs (Foci UI, etc.), then example.com,
        then any http:// tab. Returns tab_id or None.
        """
        try:
            resp = browser.list_tabs()
            if not resp.get("ok"):
                return None
            tabs = resp.get("tabs", [])
            # Priority: localhost > http:// > anything
            for tab in tabs:
                url = tab.get("url", "")
                if url.startswith("http://localhost"):
                    return tab["id"]
            for tab in tabs:
                url = tab.get("url", "")
                if url.startswith("http://") or "example.com" in url:
                    return tab["id"]
        except Exception:
            pass
        return None

    def _browser_fetch(self, url: str, parse_js: str, label: str) -> List[Dict[str, Any]]:
        """Fetch URL in background via browser eval_js, parse with DOMParser."""
        browser = self._get_browser()
        if not browser:
            return []

        # Find a tab without restrictive CSP (e.g. localhost, http://)
        tab_id = self._find_safe_tab(browser)

        try:
            resp = browser.eval_js("""
                (async function() {
                    try {
                        var resp = await fetch('""" + url + """', {credentials: 'omit'});
                        var html = await resp.text();
                        var parser = new DOMParser();
                        var doc = parser.parseFromString(html, 'text/html');
                        """ + parse_js + """
                    } catch(e) {
                        return JSON.stringify({error: e.message});
                    }
                })()
            """, tab_id=tab_id)
            if resp.get("ok") and resp.get("result"):
                raw = resp["result"]
                if isinstance(raw, str):
                    raw = json.loads(raw)
                if isinstance(raw, dict) and raw.get("error"):
                    print(f"[GoogleEngine] {label} JS error: {raw['error']}")
                    return []
                if isinstance(raw, list):
                    print(f"[GoogleEngine] {label} -> {len(raw)} results")
                    return raw
        except Exception as e:
            print(f"[GoogleEngine] {label} failed: {type(e).__name__}: {e}")
            self._browser_available = False
            self._browser_last_check = time.time()
        return []

    def search(self, query: str, max_results: int = 5,
               timelimit: Optional[str] = None,
               region: str = "wt-wt") -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote_plus(query)
        url = f"https://www.google.com/search?q={encoded}&num={max_results + 5}"
        parse_js = """
            var results = [];
            doc.querySelectorAll('div.g, div[data-hveid]').forEach(function(el) {
                var a = el.querySelector('a[href^="http"]');
                var title = el.querySelector('h3');
                var snippet = el.querySelector('[data-sncf], .VwiC3b, [style*="-webkit-line-clamp"]');
                if (a && title && title.innerText) {
                    results.push({
                        title: title.innerText,
                        url: a.href,
                        snippet: snippet ? snippet.innerText : '',
                        date: ''
                    });
                }
            });
            return JSON.stringify(results.slice(0, """ + str(max_results) + """));
        """
        return self._browser_fetch(url, parse_js, f"Google '{query[:50]}'")

    def search_news(self, query: str, max_results: int = 5,
                    timelimit: Optional[str] = "w") -> List[Dict[str, Any]]:
        encoded = urllib.parse.quote_plus(query)
        url = f"https://www.google.com/search?q={encoded}&tbm=nws&num={max_results + 5}"
        parse_js = """
            var results = [];
            doc.querySelectorAll('div.SoaBEf, div[data-hveid]').forEach(function(el) {
                var a = el.querySelector('a[href^="http"]');
                var title = el.querySelector('[role="heading"], .mCBkyc, .n0jPhd');
                var snippet = el.querySelector('.GI74Re, .Y3v8qd, .st');
                var source = el.querySelector('.NUnG9d span, .CEMjEf span');
                var dateEl = el.querySelector('.OSrXXb span, .WG9SHc span, time');
                if (a && title && title.innerText) {
                    results.push({
                        title: title.innerText,
                        url: a.href,
                        snippet: snippet ? snippet.innerText : '',
                        source: source ? source.innerText : '',
                        date: dateEl ? dateEl.innerText : ''
                    });
                }
            });
            return JSON.stringify(results.slice(0, """ + str(max_results) + """));
        """
        return self._browser_fetch(url, parse_js, f"Google News '{query[:50]}'")
