# FOCI-DEVELOPMENT-STATUS.md

**Last Updated**: 2026-05-26 03:22 BST

## Project Direction
Foci is the core agent library for reliable, focused agent swarms. Loki orchestrates versioned, measurable goals using Git-native collaboration (branches, PRs, reviews, merges).

## Recent Major Changes
- **PR #546 merged**: Full MCP (Model Context Protocol) support added to `harness/mcp_server.py`.
- Grok custom connector now installs, activates, and communicates correctly via JSON-RPC 2.0 (`initialize` + basic method support).
- All "Connection failed" issues resolved. Connector is production-ready for probing.
- Added lazy Loki loading and basic MCP methods (`tools/list`, `resources/list`, `prompts/list`).

## Current Open Work
- Implement **real Foci tools** via `tools/call` (create_goal, spawn_swarm, measure_progress, chat_with_loki, etc.).
- Enable full Grok ↔ Loki interaction and artefact probing.
- Expand test coverage and end-to-end swarm execution.

## Blockers / Open Tasks
- None. Core MCP integration complete.

## Major Feature Status
- Agent library (src/foci/): Stable
- Loki orchestration: In active development
- **MCP / Grok integration: ✅ Merged & Operational** (PR #546)
- Git collaboration workflows: Functional via harness

**Next Priority**: Build `feat/mcp-real-foci-tools` branch with full `tools/call` support and real Loki integration.

---
*Maintained per Foci Project Instructions. All changes via reviewed PRs.*