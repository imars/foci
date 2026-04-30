# src/runtime/developer_a2a_skills.py
"""A2A skill catalogue for the Foci Developer agent.

Each `AgentSkill` here is what an external A2A *caller* sees on the
Developer's agent card — i.e. what they can ask it to do. These
deliberately describe end-to-end capabilities (code editing,
investigation, commits) rather than the Developer's *internal* MCP
tool surface (`coder_run`, `git_*`, `developer_spawn`, …): A2A is
about agent-to-agent collaboration, not tool invocation, so a
caller wants to know "what can this peer accomplish for me", not
"what does it use under the hood".

Tracking that separation cleanly:
- A2A *skills* (this file)             — externally-visible capabilities
- MCP *tools* (developer_mcp_server)   — internally-used building blocks

Adding a skill here doesn't add code paths; it just advertises
something the underlying `DeveloperAgent` can already do via natural
language. The Developer's CLI is general-purpose, so a generic
`develop` skill covers most asks honestly. More specific skills
(commit-flow, research-only, etc.) can be added when callers need
typed handles to discriminate between them.
"""

from a2a.types.a2a_pb2 import AgentSkill


#: General-purpose code work in the Developer's worktree. The Developer
#: reads/edits/writes files and runs Bash subject to
#: `developer_policy.DISALLOWED_TOOLS`. This is the catch-all skill;
#: a caller who isn't sure which specific skill they want should send
#: their prompt against this one.
DEVELOP: AgentSkill = AgentSkill(
    id="develop",
    name="Develop in worktree",
    description=(
        "General-purpose code work in the Developer's current "
        "worktree: read files, edit/write, run Bash (subject to a "
        "denylist that blocks network egress, package installs, "
        "privilege escalation, and broad-stroke filesystem "
        "destruction). Returns the Developer's natural-language "
        "summary of what it did; concrete file changes land in the "
        "worktree itself."
    ),
    tags=["code", "edit", "develop", "worktree"],
    examples=[
        "Add a unit test for src/utils/foo.py covering the empty-input case.",
        "Find every use of `legacy_format` and explain what it does.",
        "Refactor `Bar.process` to take a config object instead of 5 kwargs.",
    ],
    input_modes=["text/plain"],
    output_modes=["text/plain"],
)


#: Focused git commit flow. Routes through GitExpertAgent's
#: `commit_flow` intent so its guards (conventional-message
#: validation, secret scan, access-model check on protected branches)
#: apply. Distinct from `develop` so callers can prefer the guarded
#: path when they specifically want a commit and not a free-form turn
#: that *might* commit.
COMMIT: AgentSkill = AgentSkill(
    id="commit",
    name="Stage + commit",
    description=(
        "Stage the current worktree changes and create a commit. "
        "Routes through Foci's git-expert guards: conventional-"
        "message validation, secret scan, access-model check on "
        "protected branches. Does not push."
    ),
    tags=["git", "commit"],
    examples=[
        "Commit the staged changes with a conventional message.",
        "Stage src/foo/ and commit as a refactor.",
    ],
    input_modes=["text/plain"],
    output_modes=["text/plain"],
)


#: Read-only investigation. The Developer reads files, runs
#: search/grep, and returns a written analysis without modifying
#: anything. Distinct from `develop` so callers can advertise
#: read-only intent and the Developer can refuse edit-shaped sub-asks
#: cleanly.
INVESTIGATE: AgentSkill = AgentSkill(
    id="investigate",
    name="Investigate read-only",
    description=(
        "Read-only investigation against the worktree: search, "
        "grep, file reads, summarisation. The Developer should not "
        "edit or write files for this skill — answer with a written "
        "analysis only."
    ),
    tags=["read", "investigate", "research"],
    examples=[
        "Where is the cache invalidation logic?",
        "Summarise how src/runtime/pa_runtime.py wires the agents together.",
        "Which tests exercise the streaming path?",
    ],
    input_modes=["text/plain"],
    output_modes=["text/plain"],
)


#: The default skill set advertised on the public agent card. Order
#: matters only as a UX hint to clients that render the list — keep
#: the catch-all (`develop`) first.
DEFAULT_SKILLS: list[AgentSkill] = [DEVELOP, INVESTIGATE, COMMIT]
