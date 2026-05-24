# Foci

AI personal assistant that orchestrates temporary, tightly-scoped swarms around versioned, success-measurable goals using Git collaboration.

## Model Context Protocol (MCP) Test Harness

**Targeting Model Context Protocol (MCP)** for standardized context exchange between Grok, Loki, and Foci agents.

- FastAPI MCP server: /goals, /swarms, /metrics, /context (MCP endpoint), /git/pr, /health
- /context: Core MCP method for providing structured context to models.
- Integrates with existing Foci src (Loki/Goal/Swarm).
- Run: uvicorn harness.mcp_server:app --port 8000

Added via PR #545 following all Foci Project Instructions.