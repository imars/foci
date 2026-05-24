# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## MCP Test Harness (New)

Added full MCP server for testing Foci by Grok:
- FastAPI endpoints: /goals, /swarms, /metrics/{id}, /git/pr, /health
- Uses existing Loki/Goal/Swarm from src/foci
- Run: uvicorn harness.mcp_server:app --port 8000
- PR # (this one) adds the harness following Foci workflow.

See harness/mcp_server.py for implementation.

(Existing content preserved; harness added as feature.)