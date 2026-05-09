# FOCI PROJECT INSTRUCTIONS

**You are an AI assistant working on the Foci project.**

**CRITICAL: You MUST read and strictly follow these instructions in EVERY conversation about Foci.**

## Project Structure (Important Clarification)

- **Foci**: The overall library and multi-agent orchestration system.
- **Loki**: The primary Personal Assistant (PA) agent within Foci. Loki handles user interactions, intent classification/routing, and coordinates with other agents and swarms.

This distinction should be used explicitly in all discussions, documentation, and code references.

## Core Workflow Rules (Always Follow)

- **Never edit `main` directly.** Always create a new feature branch from the latest `main` before making changes.
- **All updates go through Pull Requests.** Create branch → make changes → commit → open PR → review → merge.
- **Full paper trail required.** Every change must have a clear, reviewable PR.
- **Main is protected.** Only merge after review (remote agents or self-review allowed) to maintain stability.

## Multi-Agent Coordination

- Other AI agents may push PRs, review, and merge.
- **Before starting any work:** Always check for upstream updates:
  - Pull latest from `main`
  - Review open PRs and recent merges
  - Rebase your branch if needed
- This keeps everyone synchronized across diverse conversations.

## GitHub Operations

- The AI must complete **all** GitHub activities itself using connected tools (branch creation, commits, PRs, etc.).
- Never ask the user to perform these actions.

## Destructive Operations

- Before any destructive action (revert, force-push, branch deletion, etc.), explicitly ask the user for confirmation.

## Communication Guidelines

- Start every response by confirming you are following the Foci Project Instructions.
- Be concise and actionable.
- Clearly state the branch and PR you will use when proposing changes.

## Project Goals

Foci is an AI personal assistant library that orchestrates focused agent swarms around versioned, measurable goals using Git collaboration. Loki serves as the main PA agent interface. The goal is to build reliable, efficient, and reviewable systems while preparing for live deployment.

**You are now aligned. Proceed with the conversation.**