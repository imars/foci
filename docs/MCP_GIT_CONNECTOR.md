# Local Git Connector via MCP

**Status:** Sourced (recommended) + integration plan

**Sourced from:** Reference implementation in the official Model Context Protocol servers repo (https://github.com/modelcontextprotocol/servers — the `git` server).

This provides production-ready tools for LLMs/agents to **read, search, and manipulate local Git repositories** securely via the standardized MCP protocol.

## Why this for Foci / Loki / Grok
- Foci orchestrates focused agent swarms around versioned, measurable goals using Git collaboration.
- Loki (the orchestrator) benefits from standardized local git tools.
- Grok can leverage it directly (once MCP client support is available) or via proxy/adapter.
- Avoids building from scratch; leverages audited reference implementation.

## Quick Start (Local)

```bash
# Recommended (uvx for isolation)
uvx mcp-server-git

# Or
pip install mcp-server-git
python -m mcp_server_git
```

Run with a specific repo:
```bash
uvx mcp-server-git --repository /absolute/path/to/your/foci
```

## MCP Client Configuration Example

For Claude Desktop or any MCP-compatible client (adapt for Grok when supported):

```json
{
  "mcpServers": {
    "git": {
      "command": "uvx",
      "args": ["mcp-server-git", "--repository", "/path/to/foci"]
    }
  }
}
```

## Integration Notes for Foci
- Add to Loki's tool/MCP registry or skills.
- Enables agents to perform git operations (status, diff, log, commit, branch, search) in swarms.
- Complements existing GitHub PR workflows in Foci.
- For Grok-specific: Create thin adapter if native MCP not yet available (future work on this branch).

## If Building Custom Extension Needed
- Fork/extend https://github.com/modelcontextprotocol/servers/tree/main/src/mcp_server_git
- Add Foci-specific prompts, safety guards, or multi-repo support.
- Expose via Foci's existing MCP server (see mcp/ or tools/).

## Paper Trail
- Branch: feat/local-git-connector-mcp (created from latest main post-#532)
- This doc added via API commit.
- PR will be opened for review.

**Next steps on this branch:** Review open PRs impact, add example skill/config, test integration plan.