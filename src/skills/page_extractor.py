# src/skills/page_extractor.py
"""
PageExtractor — extract readable article content from web pages.

Primary:  Browser eval_js → fetch() + DOMParser + Readability.js
Fallback: trafilatura Python library (when browser unavailable)
"""
import json
import time
from pathlib import Path
from typing import Dict, Optional

_BROWSER_RETRY_INTERVAL = 30
_MAX_CONTENT_LENGTH = 8000


class PageExtractor:
    """Extract clean article text from web pages."""

    def __init__(self):
        self._browser = None
        self._browser_available: Optional[bool] = None
        self._browser_last_check = 0.0
        self._readability_js: Optional[str] = None

    def _get_browser(self):
        """Lazy-load browser with resilient retry (30s cooldown)."""
        if self._browser_available is False:
            if time.time() - self._browser_last_check < _BROWSER_RETRY_INTERVAL:
                return None
            self._browser_available = None

        if self._browser_available is None:
            try:
                from src.skills.browser_skill import get_browser_skill
                self._browser = get_browser_skill()
                self._browser.ping()
                self._browser_available = True
                self._browser_last_check = time.time()
            except Exception:
                self._browser_available = False
                self._browser_last_check = time.time()
                self._browser = None
        return self._browser

    def _get_readability_js(self) -> str:
        """Load Readability.js source from bundled asset."""
        if self._readability_js is None:
            js_path = Path(__file__).parent.parent / "assets" / "Readability.js"
            if js_path.exists():
                self._readability_js = js_path.read_text(encoding="utf-8")
            else:
                print(f"[PageExtractor] Readability.js not found at {js_path}")
                self._readability_js = ""
        return self._readability_js

    def extract(self, url: str, timeout: int = 15) -> Optional[Dict[str, str]]:
        """Extract page content. Returns {"title", "content", "excerpt"} or None."""
        result = self._extract_browser(url)
        if result:
            return result
        return self._extract_trafilatura(url)

    def _find_safe_tab(self, browser) -> int | None:
        """Find a tab where eval_js won't be blocked by CSP."""
        try:
            resp = browser.list_tabs()
            if not resp.get("ok"):
                return None
            tabs = resp.get("tabs", [])
            for tab in tabs:
                tab_url = tab.get("url", "")
                if tab_url.startswith("http://localhost"):
                    return tab["id"]
            for tab in tabs:
                tab_url = tab.get("url", "")
                if tab_url.startswith("http://") or "example.com" in tab_url:
                    return tab["id"]
        except Exception:
            pass
        return None

    def _extract_browser(self, url: str) -> Optional[Dict[str, str]]:
        """Extract via browser: fetch + DOMParser + Readability.js."""
        browser = self._get_browser()
        if not browser:
            return None

        readability_src = self._get_readability_js()
        if not readability_src:
            return None

        # Escape single quotes in URL for JS string literal
        safe_url = url.replace("'", "\\'")

        # Find a tab without restrictive CSP
        tab_id = self._find_safe_tab(browser)

        js_code = f"""
        (async function() {{
            try {{
                var resp = await fetch('{safe_url}', {{credentials: 'omit'}});
                var html = await resp.text();
                var parser = new DOMParser();
                var doc = parser.parseFromString(html, 'text/html');
                var base = doc.createElement('base');
                base.href = '{safe_url}';
                doc.head.appendChild(base);

                // Inject Readability
                {readability_src}

                var article = new Readability(doc).parse();
                if (!article) return JSON.stringify({{error: 'not parseable'}});
                return JSON.stringify({{
                    title: article.title || '',
                    content: (article.textContent || '').substring(0, {_MAX_CONTENT_LENGTH}),
                    excerpt: article.excerpt || ''
                }});
            }} catch(e) {{
                return JSON.stringify({{error: e.message}});
            }}
        }})()
        """

        try:
            resp = browser.eval_js(js_code, tab_id=tab_id)
            if resp.get("ok") and resp.get("result"):
                raw = resp["result"]
                if isinstance(raw, str):
                    raw = json.loads(raw)
                if isinstance(raw, dict):
                    if raw.get("error"):
                        print(f"[PageExtractor] Readability error for {url[:60]}: {raw['error']}")
                        return None
                    print(f"[PageExtractor] Extracted {len(raw.get('content', ''))} chars from {url[:60]}")
                    return raw
        except Exception as e:
            print(f"[PageExtractor] Browser extraction failed: {e}")
            self._browser_available = False
            self._browser_last_check = time.time()

        return None

    def _extract_trafilatura(self, url: str) -> Optional[Dict[str, str]]:
        """Fallback extraction via trafilatura."""
        try:
            import trafilatura
        except ImportError:
            print("[PageExtractor] trafilatura not installed, skipping fallback")
            return None

        try:
            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return None
            text = trafilatura.extract(downloaded, include_comments=False)
            if not text:
                return None
            content = text[:_MAX_CONTENT_LENGTH]
            print(f"[PageExtractor] trafilatura extracted {len(content)} chars from {url[:60]}")
            return {
                "title": "",
                "content": content,
                "excerpt": text[:200],
            }
        except Exception as e:
            print(f"[PageExtractor] trafilatura failed for {url[:60]}: {e}")
            return None
