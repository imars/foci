# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Run command (shared foci-venv, src layout):**
```bash
cd /Users/ian/dev/projects/agents/foci
PYTHONPATH=. uvicorn harness.mcp_server:app --reload --port 8000
```

- Server adds `src/` internally for correct `from foci.loki import Loki`.
- /context = Model Context Protocol endpoint.
- PR #545 ready.

Use the curl tests from previous messages.