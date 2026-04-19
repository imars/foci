# Agents as markdown (focus_022)

Foci supports authoring simple agents as `.md` files under
`config/agents/`, picked up on boot and registered alongside the
Python-class agents. Mirrors Claude Code's subagent markdown shape.

## Schema

```markdown
---
name: my_agent                        # REQUIRED — registry key
description: One-line summary.        # optional
model_hint: claude-sonnet-4-20250514  # optional — UI / routing hint
skills:                               # optional — advisory allowlist
  - file_skill
  - db_skill
tags:                                 # optional — for filtering
  - utility
---

Your system prompt body goes here. Markdown is preserved verbatim.
Multiple paragraphs fine.
```

## Loader semantics

- Only files matching `*.md` directly under the directory are loaded
  (no recursion into subdirectories — keep the surface flat for
  discoverability).
- A **broken file never prevents the others from loading**. Per-file
  parse errors log a WARN and are skipped.
- A **Python-class agent with the same name always wins** — the
  markdown version is skipped with a WARN. This keeps refactors
  from silently overriding the core pipeline agents.
- `skills` in the frontmatter is **advisory**. Runtime permission
  checks (focus_013 inc.4) remain authoritative — the loader does
  not grant capabilities, it just names the ones this agent is
  expected to use.

## Use cases

1. **Utility agents** (summariser, renamer, classifier) that are
   essentially "a system prompt + an LLM call" — no pipeline, no
   state machine.
2. **Domain specialists** that wrap a known playbook in prose
   (e.g. a "PR-reviewer" agent that carries Foci's code-review
   guidelines).
3. **Quick experiments** — spin up a new role in under a minute,
   keep it if it earns its place, delete the file otherwise.

## What markdown agents are NOT

- They are **not pipeline nodes** — LangGraph still runs the Python
  classes for Planner / Architect / Coder / Tester.
- They **don't persist state across turns** by themselves — callers
  must thread the conversation history into the prompt or use
  SimpleMemory/VectorMemory directly.
- They **don't replace** focus_014's slash-command surface for
  user-invokable one-shot operations. Slash commands wrap skills;
  markdown agents wrap LLM prompts.

## Example

See `config/agents/summariser.md` for a working reference that
uses every supported frontmatter field.

## Real-world example: Writer (focus_025)

[config/agents/writer.md](../config/agents/writer.md) is the first
non-trivial markdown agent — a general-purpose prose agent that the
[loki_planner](../src/api/loki_planner.py) routes prose-keyword
prompts to (with a priority override that bypasses the code
pipeline). Its frontmatter:

```markdown
---
name: writer
description: General-purpose prose agent. Produces writing in whichever voice is passed in the user prompt.
model_hint: claude-sonnet-4-5
skills:
  - file_skill
tags:
  - utility
  - writing
---
```

Writer demonstrates two patterns the loader and dispatch layer
support beyond the summariser reference:

1. **Caller-injected context** — the user prompt carries a voice
   bundle (identity files + style guide + tuning forks) assembled
   by the [voice pipeline](VOICES.md). The markdown agent stays
   voice-agnostic; the contract is "embody whichever voice is
   passed in the prompt."
2. **Two-turn dispatch** — `runtime_wrapper` calls the agent twice
   (draft → self-check rewrite) and writes the final result via
   `FileSkill` against the standard permission matrix. The agent
   itself is unaware of the second turn; the orchestration is in
   the dispatch branch, not the prompt.

The takeaway: a markdown agent is a *role*, not a *pipeline*. Wrap
it in a runtime dispatch when you need multi-turn flow or file
output, but keep the prompt itself focused on identity + behavior.
