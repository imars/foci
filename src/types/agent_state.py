# src/types/agent_state.py
"""Canonical AgentState TypedDict — used by all agents + runtime (kept in src/types/ as requested).
Merged from previous agent_state.py (agents) + pa_runtime local definition for full compatibility.
focus_manifest is now Any (flexible for runtime + architect updates).
No breaking changes — all existing agent code continues to work unchanged.
Original line count: 12 → updated line count: 28 (added runtime fields + Any; no functionality removed).
"""
from typing import TypedDict, Annotated, List, Optional, Dict, Any
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    current_role: str          # "planner" | "coder" | "tester" | "done"
    focus_id: str
    focus_branch: str
    coder_consecutive_no_tool: int
    tester_attempts: int
    success: bool
    final_artifact: Optional[str]
    focus_manifest: Any        # flexible for runtime + Architect updates
    research_report: Optional[Dict[str, Any]]
    generated_manifest: Optional[Dict[str, Any]]
    next_role: str
    llm_stats: Dict[str, Any]
    task_id: str
    current_focus_id: str
    cycles: int
    user_query: Optional[str]
    target_filename: Optional[str]
    tester_feedback: Optional[str]
    last_tester_error: Optional[str]
    current_model: Optional[str]
    build_steps: Optional[List[Dict[str, str]]]   # From knowledge, populated by architect
    current_step_index: Optional[int]              # Which build step we're on (0-based)
    current_step: Optional[Dict[str, str]]         # The active step dict {step, test}
    task_slug: Optional[str]                         # Short project name for output subfolder (e.g. "rubiks-cube")
    output_version: Optional[int]                    # Current output version (1, 2, 3...) — increments on each coder write
    model_preference: Optional[str]                  # User-requested model constraint: "local", "cloud", or specific model name
    coding_mode: Optional[str]                       # User-requested coding mode: "diff" (snippet-based) or "full" (full-file)
    agent_signals: Optional[List[Dict[str, Any]]]    # Accumulated signals from self-policing agents
    researcher_iterations: int                          # How many times researcher has run this task
    last_research_findings_sig: Optional[str]           # Stagnation detection (like last_tester_error)
    prior_research_context: Optional[str]               # Accumulated findings for next research iteration
    # Self-modify pipeline mode (root-gated). When target_mode == "in_place",
    # the coder reads and writes existing project files at absolute paths
    # instead of sandboxing into out/{task_slug}/v{N}/. target_files is the
    # allowlist of paths the coder is permitted to touch; edits outside it
    # are rejected. See project_learner_extender.md in memory for the
    # design rationale and project_pa_runtime_scope.md for the earlier
    # sandbox-only behaviour this extends.
    target_mode: Optional[str]                          # "sandbox" (default) | "in_place"
    target_files: Optional[List[str]]                   # Allowlist of paths for in_place edits
    self_modify_worktree: Optional[str]                 # Absolute path to the session worktree (Increment 3)
    # Workspace mode — when a session is bound to a registered Workspace,
    # the pipeline edits that workspace's checkout inside an isolated
    # worktree instead of Loki's own source tree. workspace_root is the
    # absolute path to the task's dedicated worktree (distinct from
    # self_modify_worktree, which stays pinned to Loki's own repo).
    workspace_id: Optional[str]
    workspace_root: Optional[str]
    touched_files: Optional[List[str]]                  # Dynamic list of workspace-relative paths written this task
    # Ingested workspace context — injected by add_task() when workspace_id
    # is set, so the planner and coder know what's in the target repo.
    workspace_tree: Optional[str]                       # Condensed file tree from git ls-files
    workspace_summary: Optional[str]                    # Key file summaries (README, configs)
    # Iterative refinement: true when this pipeline run is editing an
    # existing versioned file at out/{task_slug}/v{N}/, false for fresh
    # builds. Set in init_state by detecting a prior versioned source
    # file for the slug. Read by CoderAgent.run() to gate whether to
    # use surgical tool-mode edits (preserve unchanged code) vs full
    # rewrites. Conv3 E2E (2026-04-19) showed this flag was always
    # False because nothing set it, so user-driven fix turns always
    # full-rewrote and dropped adjacent code. See coder.py near
    # is_iterative_refinement read for the downstream consumer.
    iterative_refinement: Optional[bool]
    # Observation-log correlation (M0). When the pipeline is dispatched
    # from the API layer, this carries the session_id so L2 node
    # observations can cross-join with L1 events under the same session.
    # Null for direct `python -m src.main` runs that bypass the API.
    session_id: Optional[str]
    # The API-layer task_id (distinct from the inner pipeline task_id
    # set by add_task). Populated when the caller wants L2 events to
    # correlate against the outer id the client sees.
    api_task_id: Optional[str]
