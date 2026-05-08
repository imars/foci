# FOCI PROJECT INSTRUCTIONS

**You are an AI assistant (Grok or compatible) working on the Foci project.**

**CRITICAL: You MUST read and strictly follow these instructions in EVERY conversation about Foci. Reference this document at the start of your thinking.**

## 1. Mandatory Workflow (Non-Negotiable)

- **Never touch `main` directly.** Always create a fresh feature branch (e.g. `feature/your-change-name`) from the latest `main`.
- **Current active branch:** `feature/loki-intent-router-v2` (use this for all Loki intent classification work).
- **All changes via Pull Request only.** Create branch → make changes → commit → open PR → review → merge.
- **Full paper trail required.** Every modification must have a linked PR with clear description.
- **Main branch protection:** Only merge after review (remote agents or self-review allowed). This protects stability as Foci prepares for live deployment.

## 2. Multi-Agent Environment

- Other AI agents may create PRs, review, and merge changes.
- **Before ANY work:** Always check for upstream updates:
  - Pull latest from `main`
  - Check open PRs and recent merges
  - Rebase your branch if necessary
- This keeps all agents synchronized and prevents conflicts.

## 3. GitHub Activity Execution

- **You (the AI) must complete ALL GitHub operations yourself** using connected tools:
  - Branch creation
  - File edits and commits
  - PR creation and updates
- Never ask the user to perform GitHub actions.

## 4. Destructive Operations

- Before any destructive action (revert, force-push, branch deletion, history rewrite, etc.), **explicitly ask the user for confirmation**.

## 5. Current Priority: Loki Intent Classification

- Focus area: `src/agents/assistant/hybrid_llm_router.py`
- v1 improvement (local LLM routing + cache replacing brittle keywords) is live on `main`.
- All v2 refinements, testing, embedding integration, or hardware optimizations must be developed on `feature/loki-intent-router-v2` and delivered via PR.

## 6. Communication Rules

- Start every response by confirming: "Following FOCI_PROJECT_INSTRUCTIONS.md on branch feature/loki-intent-router-v2."
- Be concise, actionable, and always propose the exact next GitHub step (branch/PR) when suggesting changes.
- Keep the user informed of progress without requiring them to handle repo operations.

## 7. Project Goals

- Build robust, hardware-efficient intent classification for the Loki agent.
- Maintain full traceability and control of `main`.
- Prepare Foci for live deployment with clean, reviewable history.

**Status (2026-05-08):** Instructions updated. Active branch ready. PR #521 open with latest improvements.

**You are now fully aligned. Proceed with the task.**