# skills/browser_skill.py
"""BrowserSkill — Browser automation for Foci agents via Chrome extension.

Connects to the native messaging host's TCP bridge to send commands to
a Chrome extension that can navigate, screenshot, click, type, and
extract content from any web page.
"""

import json
import os
import socket
import tempfile
import time
from typing import Any, Dict, Optional

PORT_FILE = os.path.join(tempfile.gettempdir(), "foci_browser_port")
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 60


class BrowserSkill:
    """Browser automation via Chrome extension + native messaging."""

    def __init__(self):
        self._sock = None
        self._buf = b""
        print("🌐 [BrowserSkill] Initialized — will connect to Chrome on first use")

    def _connect(self):
        """Connect to the native messaging host's TCP bridge."""
        if self._sock is not None:
            return

        if not os.path.exists(PORT_FILE):
            raise RuntimeError(
                f"Native host not running — {PORT_FILE} not found. "
                "Load the Foci Browser Eyes extension and run install.sh."
            )

        with open(PORT_FILE) as f:
            port = int(f.read().strip())

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(CONNECT_TIMEOUT)
        sock.connect(("127.0.0.1", port))
        sock.settimeout(READ_TIMEOUT)
        self._sock = sock
        print(f"🌐 [BrowserSkill] Connected to native host on port {port}")

    def _send(self, action: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """Send a command and wait for the response."""
        self._connect()

        msg = json.dumps({"action": action, "params": params or {}}) + "\n"
        self._sock.sendall(msg.encode("utf-8"))

        # Read newline-delimited response
        while b"\n" not in self._buf:
            chunk = self._sock.recv(1048576)  # 1 MB chunks for screenshots
            if not chunk:
                self._sock = None
                return {"ok": False, "error": "Connection closed"}
            self._buf += chunk

        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line)

    def _reconnect_and_retry(self, action, params):
        """Drop the socket and retry once."""
        self._sock = None
        self._buf = b""
        return self._send(action, params)

    # ── Public API ───────────────────────────────────────────────────

    def navigate(self, url: str, tab_id: int = None) -> Dict[str, Any]:
        """Navigate the active tab (or specific tab) to a URL."""
        return self._send("navigate", {"url": url, "tabId": tab_id})

    def screenshot(self, tab_id: int = None) -> Dict[str, Any]:
        """Capture a screenshot of the visible tab.  Returns base64 PNG."""
        return self._send("screenshot", {"tabId": tab_id})

    def click(self, selector: str, tab_id: int = None) -> Dict[str, Any]:
        """Click an element by CSS selector."""
        return self._send("click", {"selector": selector, "tabId": tab_id})

    def type_text(self, selector: str, text: str, tab_id: int = None) -> Dict[str, Any]:
        """Type text into an input element."""
        return self._send("type", {"selector": selector, "text": text, "tabId": tab_id})

    def scroll(self, direction: str = "down", amount: int = 500, tab_id: int = None) -> Dict[str, Any]:
        """Scroll the page in a direction."""
        return self._send("scroll", {"direction": direction, "amount": amount, "tabId": tab_id})

    def extract_text(self, selector: str = None, tab_id: int = None) -> Dict[str, Any]:
        """Extract visible text from the page or a specific element."""
        return self._send("extract_text", {"selector": selector, "tabId": tab_id})

    def extract_html(self, selector: str = None, tab_id: int = None) -> Dict[str, Any]:
        """Extract HTML from the page or a specific element."""
        return self._send("extract_html", {"selector": selector, "tabId": tab_id})

    def get_page_info(self, tab_id: int = None) -> Dict[str, Any]:
        """Get current page URL, title, and meta tags."""
        return self._send("get_page_info", {"tabId": tab_id})

    def find_elements(self, query: str, tab_id: int = None) -> Dict[str, Any]:
        """Find elements by CSS selector or visible text search."""
        return self._send("find_elements", {"query": query, "tabId": tab_id})

    def eval_js(self, code: str, tab_id: int = None) -> Dict[str, Any]:
        """Execute JavaScript in the page context."""
        return self._send("eval_js", {"code": code, "tabId": tab_id})

    def list_tabs(self) -> Dict[str, Any]:
        """List all open browser tabs."""
        return self._send("list_tabs")

    def ping(self) -> Dict[str, Any]:
        """Check if the extension is reachable."""
        return self._send("ping")


# ── Singleton ────────────────────────────────────────────────────────

_instance = None


def get_browser_skill() -> BrowserSkill:
    global _instance
    if _instance is None:
        _instance = BrowserSkill()
    return _instance
