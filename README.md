# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Correct run command (shared foci-venv, avoids types shadowing):**
```bash
cd /Users/ian/dev/projects/agents/foci
PYTHONPATH=. uvicorn harness.mcp_server:app --reload --port 8000
```

- The server now safely adds `src` internally.
- /context is the Model Context Protocol endpoint.
- PR #545 updated.

Test with curl examples from earlier.