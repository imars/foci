# FOCI-DEVELOPMENT-STATUS.md

**Last Updated**: 2026-05-25 22:50 BST

## Project Direction
Foci is the core agent library for reliable, focused agent swarms. Loki orchestrates versioned, measurable goals using Git-native collaboration (branches, PRs, reviews, merges).

## Recent Major Changes
- MCP harness (`imars/foci-mcp-harness`) now exposes public `/` and `/manifest` endpoints for Grok custom connector installation (PR #5 in harness repo).
- Resolved "Connection failed" during Grok connector registration while preserving `X-API-Key` auth on functional endpoints.

## Current Open Work
- Validate Grok custom connector installation end-to-end with ngrok + live Grok UI.
- Expand harness test coverage for goal versioning and swarm metrics.
- Continue parallel claude/* agent backend work.

## Blockers / Open Tasks
- None critical. Awaiting user confirmation that Grok connector now installs cleanly.

## Major Feature Status
- Agent library (src/foci/): Stable
- Loki orchestration: In active development
- MCP / Grok integration: **Fixed in PR #5 (draft)** — ready for merge after validation
- Git collaboration workflows: Functional via harness

**Next Priority**: Merge harness PR #5, then test full Loki + Grok swarm execution loop.

---
*Maintained per Foci Project Instructions. All changes via reviewed PRs.*