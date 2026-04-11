# src/skills/mcp_client.py
"""
MCPClient — singleton MCP client managing connections to multiple MCP servers.

Bridges the async MCP Python SDK into Foci's synchronous skill system via a
dedicated background event loop thread. Connections are lazy (established on
first tool use) and cleaned up on process exit.

Config: config/mcp_servers.yaml
"""
import asyncio
import atexit
import logging
import os
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config path resolution
# ---------------------------------------------------------------------------
_CONFIG_CANDIDATES = [
    Path("config/mcp_servers.yaml"),
    Path(__file__).resolve().parents[2] / "config" / "mcp_servers.yaml",
]


def _find_config() -> Optional[Path]:
    for p in _CONFIG_CANDIDATES:
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------
class MCPClient:
    """Manages connections to multiple MCP servers defined in YAML config."""

    def __init__(self, config_path: Optional[str] = None):
        self._server_configs: Dict[str, dict] = {}
        self._sessions: Dict[str, ClientSession] = {}
        self._stacks: Dict[str, AsyncExitStack] = {}
        self._tools_cache: Dict[str, List[dict]] = {}
        self._server_locks: Dict[str, threading.Lock] = {}

        # Background event loop for async MCP operations
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._loop_lock = threading.Lock()

        self._load_config(config_path)
        atexit.register(self.shutdown)

    # ── Config ─────────────────────────────────────────────────────────

    def _load_config(self, config_path: Optional[str] = None):
        path = Path(config_path) if config_path else _find_config()
        if not path or not path.exists():
            logger.warning("[MCPClient] No mcp_servers.yaml found — no MCP servers configured")
            return

        with open(path) as f:
            data = yaml.safe_load(f) or {}

        servers = data.get("servers", {})
        for name, cfg in servers.items():
            if cfg.get("enabled", True):
                self._server_configs[name] = cfg
                self._server_locks[name] = threading.Lock()

        if self._server_configs:
            names = list(self._server_configs.keys())
            logger.info(f"[MCPClient] Loaded {len(names)} server(s): {names}")
        else:
            logger.info("[MCPClient] No enabled MCP servers in config")

    def reload_config(self, config_path: Optional[str] = None):
        """Reload server config. Does not disconnect existing sessions."""
        self._load_config(config_path)

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_headers(headers: Optional[dict]) -> Optional[Dict[str, str]]:
        """Resolve ${ENV_VAR} references in header values."""
        if not headers:
            return None
        return {k: os.path.expandvars(v) for k, v in headers.items()}

    # ── Async bridge ───────────────────────────────────────────────────

    def _ensure_loop(self):
        if self._loop is not None and self._loop.is_running():
            return
        with self._loop_lock:
            if self._loop is not None and self._loop.is_running():
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever,
                name="mcp-event-loop",
                daemon=True,
            )
            self._thread.start()

    def _run_async(self, coro, timeout: float = 30) -> Any:
        """Submit async coroutine to background loop and block for result."""
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    # ── Connection lifecycle ───────────────────────────────────────────

    def _ensure_connected(self, server_name: str):
        if server_name not in self._server_configs:
            raise ValueError(f"Unknown MCP server: {server_name}")
        if server_name in self._sessions:
            return
        lock = self._server_locks.get(server_name)
        if lock is None:
            lock = threading.Lock()
            self._server_locks[server_name] = lock
        with lock:
            if server_name in self._sessions:
                return
            self._run_async(self._connect_async(server_name), timeout=60)

    async def _connect_async(self, server_name: str):
        cfg = self._server_configs[server_name]
        transport_type = cfg.get("transport", "stdio")
        stack = AsyncExitStack()

        try:
            if transport_type == "stdio":
                params = StdioServerParameters(
                    command=cfg["command"],
                    args=cfg.get("args", []),
                    env={**os.environ, **cfg.get("env", {})} if cfg.get("env") else None,
                )
                transport = await stack.enter_async_context(stdio_client(params))
            elif transport_type == "sse":
                from mcp.client.sse import sse_client
                headers = self._resolve_headers(cfg.get("headers"))
                transport = await stack.enter_async_context(
                    sse_client(cfg["url"], headers=headers)
                )
            elif transport_type == "http":
                from mcp.client.streamable_http import streamablehttp_client
                headers = self._resolve_headers(cfg.get("headers"))
                transport = await stack.enter_async_context(
                    streamablehttp_client(cfg["url"], headers=headers)
                )
            else:
                raise ValueError(f"Unknown transport: {transport_type}")

            read_stream, write_stream = transport[0], transport[1]
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()

            # Cache available tools
            tools_result = await session.list_tools()
            self._tools_cache[server_name] = [
                {
                    "server": server_name,
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": t.inputSchema if hasattr(t, "inputSchema") else {},
                }
                for t in tools_result.tools
            ]

            self._stacks[server_name] = stack
            self._sessions[server_name] = session

            tool_names = [t["name"] for t in self._tools_cache[server_name]]
            logger.info(f"[MCPClient] Connected to '{server_name}' — tools: {tool_names}")

        except Exception as e:
            logger.error(f"[MCPClient] Failed to connect to '{server_name}': {e}")
            await stack.aclose()
            raise

    def disconnect(self, server_name: str):
        """Disconnect a specific server."""
        if server_name not in self._sessions:
            return
        self._sessions.pop(server_name, None)
        self._tools_cache.pop(server_name, None)
        stack = self._stacks.pop(server_name, None)
        if stack:
            try:
                self._run_async(stack.aclose(), timeout=10)
            except Exception as e:
                logger.debug(f"[MCPClient] async cleanup for '{server_name}': {e}")
        logger.info(f"[MCPClient] Disconnected from '{server_name}'")

    def is_connected(self, server_name: str) -> bool:
        return server_name in self._sessions

    @property
    def server_names(self) -> List[str]:
        return list(self._server_configs.keys())

    # ── Tool discovery & invocation ────────────────────────────────────

    def list_tools(self, server_name: Optional[str] = None) -> List[dict]:
        """List available tools. Connects lazily if needed.
        Returns [{"server", "name", "description", "input_schema"}].
        """
        if server_name:
            self._ensure_connected(server_name)
            return list(self._tools_cache.get(server_name, []))

        # All servers
        all_tools = []
        for name in self._server_configs:
            try:
                self._ensure_connected(name)
                all_tools.extend(self._tools_cache.get(name, []))
            except Exception as e:
                logger.warning(f"[MCPClient] Could not list tools for '{name}': {e}")
        return all_tools

    def call_tool(self, server_name: str, tool_name: str,
                  arguments: Optional[dict] = None,
                  timeout: float = 30) -> Any:
        """Call a tool on an MCP server. Returns the result content.
        Auto-connects if needed.
        """
        self._ensure_connected(server_name)
        session = self._sessions.get(server_name)
        if not session:
            raise ConnectionError(f"No active session for '{server_name}'")

        try:
            result = self._run_async(
                session.call_tool(tool_name, arguments or {}),
                timeout=timeout,
            )
            # Extract text content from MCP result
            if hasattr(result, "content") and result.content:
                parts = []
                for item in result.content:
                    if hasattr(item, "text"):
                        parts.append(item.text)
                    elif hasattr(item, "data"):
                        parts.append(str(item.data))
                    else:
                        parts.append(str(item))
                return "\n".join(parts) if parts else ""
            return str(result)
        except Exception as e:
            logger.error(f"[MCPClient] call_tool '{server_name}/{tool_name}' failed: {e}")
            # Mark session as dead so next call reconnects
            self._sessions.pop(server_name, None)
            self._stacks.pop(server_name, None)
            self._tools_cache.pop(server_name, None)
            raise

    # ── Shutdown ───────────────────────────────────────────────────────

    def shutdown(self):
        """Disconnect all servers and stop the background event loop."""
        for name in list(self._sessions.keys()):
            try:
                self.disconnect(name)
            except Exception:
                pass
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        self._loop = None
        self._thread = None


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------
_instance: Optional[MCPClient] = None


def get_mcp_client() -> MCPClient:
    global _instance
    if _instance is None:
        _instance = MCPClient()
    return _instance
