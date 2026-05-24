# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Run command (final robust version):**
```bash
cd /Users/ian/dev/projects/agents/foci
PYTHONPATH=. uvicorn harness.mcp_server:app --reload --port 8000
```

- Server starts with mock or real Loki.
- /health shows using_real_loki status.
- PR #545 ready for testing the branch.

Use curl examples from earlier messages.