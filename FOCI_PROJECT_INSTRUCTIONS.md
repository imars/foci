# Foci Project Instructions for AI Assistants & Agents

**Purpose:** This document ensures every conversation and AI agent working on the Foci project follows a consistent, safe, and reviewable workflow as we prepare the project for live deployment.

## Core Workflow Rules (Mandatory for All Interactions)

- **Branching Policy:** Never commit or edit directly on `main`. Always create a new feature branch (e.g., `feature/descriptive-name`) from the latest `main` before any changes. The current active development branch for Loki intent classification work is `feature/loki-intent-router-v2`.

- **Pull Request Only Policy:** All updates, features, bug fixes, documentation, and improvements **must** be delivered via a new Pull Request (PR). 
  - The AI assistant (Grok) will create the branch, make commits, and open the PR using connected GitHub tools.
  - Every PR must have a clear title, detailed description, and link to any relevant issues or previous PRs.
  - Reviewers can be remote collaborators or self-review (project owner can approve).

- **Review & Merge Cycle:** 
  - PRs require review before merging.
  - Full paper trail is mandatory: every change to the codebase must have an associated PR with history.
  - `main` remains protected. Only merge after approval to maintain stability as Foci prepares for live deployment.

- **Multi-Agent Coordination:** Other AI agents may also push PRs, review changes, and merge them. Therefore, **before starting any work, always check for upstream updates**:
  - Pull the latest changes from `main`
  - Review open PRs and recent merges
  - Rebase or merge your branch with the latest `main` if needed
  - This prevents conflicts and ensures all agents stay in sync.

- **AI Execution of GitHub Activities:** Grok is fully responsible for completing **all** GitHub operations itself (branch creation, file edits, commits, PR opening, etc.). No manual steps or credentials are required from the user.

- **Destructive Operations:** Before performing any destructive action (revert, force-push, branch deletion, history rewrite, etc.), Grok **must explicitly ask the user for confirmation**.

- **Current Focus Area — Intent Classification for Loki Agent:**
  - The hybrid intent routing logic is in `src/agents/assistant/hybrid_llm_router.py`.
  - v1 improvement (replacing brittle keyword "regex" matching with optimized small local LLM routing + caching) is live on `main`.
  - All future refinements, testing, and enhancements must be developed on `feature/loki-intent-router-v2` and delivered via PR.

## Communication & Conversation Guidelines

- At the start of any new conversation about Foci, reference this file to confirm workflow awareness.
- When proposing or executing changes, always state the branch and PR that will be used.
- Keep responses concise, actionable, and strictly compliant with the rules above.

## Project Status (Updated 2026-05-08)

- Improvement to Loki's intent classification (local LLM routing for better accuracy on limited hardware) is merged to `main`.
- Active branch: `feature/loki-intent-router-v2` (ready for next iteration of intent classification work).
- Goal: Production-ready, robust, hardware-efficient intent classification with full traceability.

This ensures control, traceability, safety, and a clean paper trail as Foci moves toward live deployment.