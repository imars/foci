# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Run command for shared venv (foci-venv):**
```bash
cd /Users/ian/dev/projects/agents/foci
PYTHONPATH=src:. uvicorn harness.mcp_server:app --reload --port 8000
```

- /context : Core Model Context Protocol endpoint
- All other endpoints for goals, swarms, metrics, Git simulation
- PR #545 (updated with venv fix)

Test with the curl examples from previous messages.