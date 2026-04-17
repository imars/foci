# Proactivity migration (focus_018)

## TL;DR

The four proactivity levels were **relabelled and rescoped** to match
their original design intent. If you were on the previous default
(level 1, formerly "Suggestive"), the closest equivalent post-migration
is **level 2 ("Active")**. Level 1 is now chat-first.

## Old vs. new

| Level | Before (pre-018) | After (post-018) |
|---|---|---|
| 0 | **Reactive** — skip execution entirely | **Silent** — Loki replies, no agents dispatched |
| 1 | **Suggestive** — run full pipeline on any build keyword (default) | **Chat** — Loki decides per-turn; pipeline only when Loki's plan says so |
| 2 | **Active** — auto-execute builds (requires long-press) | **Active** — aggressive auto-pipeline on build-style prompts |
| 3 | **Root** — autonomous observability + intervention | **Root** — unchanged |

## Why the change

The old level 1 forced the full pipeline (Planner → Architect → Coder →
Tester) on every prompt containing a build keyword, even when the user
just wanted to chat. That's closer to today's level 2 than to what
"default user-facing" should be. Level 1 is now Claude Code-shaped:
Loki converses, reasons per-turn whether a request needs agent work,
and spawns only the specific agents its plan chose.

## What you need to do

- **If you want the old "any build keyword spawns the pipeline"
  behaviour**, bump your session to level 2. The long-press gate on
  the Loki badge has been removed from the level-1→level-2 transition
  so the click cycle 0 → 1 → 2 is sufficient.
- **If you liked the old level 0 ("do nothing")**, note that it's
  been rebalanced to "Silent chat" — Loki will still reply, but no
  agents run. This is almost always more useful than the pre-018
  reactive-silence behaviour.
- **Level 3 (root) is unchanged.** Long-press on Loki to enter/exit.

## Internal notes

- The proactivity setting persists across server restarts via
  `SessionStore.get_setting('proactivity')`.
- `GET /api/settings/proactivity` now returns a `labels` block; clients
  should prefer that over hardcoding level names.
- The `proactive_override` keyword detection in `runtime_wrapper` now
  fires at `proactivity >= 2` (was `>= 1`).
