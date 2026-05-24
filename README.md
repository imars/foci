# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Run command (works even if foci package not installed in venv):**
```bash
cd /Users/ian/dev/projects/agents/foci
PYTHONPATH=. uvicorn harness.mcp_server:app --reload --port 8000
```

- Server now includes mock fallback for Loki so it starts immediately.
- /health shows "using_real_loki": false until package is importable.
- /context = Model Context Protocol endpoint.
- PR #545 updated with final robust version.

Test with curl examples.