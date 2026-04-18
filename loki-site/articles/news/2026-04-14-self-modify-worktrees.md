---
slug: self-modify-worktrees
kind: headliner
category: Foci Core · Safety
title: "!self_modify graduates: worktree isolation makes in-place edits safe"
date: 2026-04-14
attribution: filed from the pipeline
---

The third increment of Loki's self-modify pipeline has landed, and with it the feature is finally safe to leave unattended. Every run now gets its own git worktree under `.claude/worktrees/`, a fresh branch cut from HEAD, and a strict edit allowlist. Commits land on the session's branch inside the worktree — *main is never touched*.

Increment 2 proved the plumbing; this increment fixes the bug it surfaced (commits were landing on main because the session was creating a branch without checking it out). Concurrent self-modify runs can now happen without stepping on each other, and a botched run can't corrupt the working tree. Review, merge, discard — the human stays in the loop, by default.
