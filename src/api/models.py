"""Pydantic models for the Foci API."""
from pydantic import BaseModel
from typing import Optional


class TaskSubmission(BaseModel):
    prompt: str
    session_id: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str


class MessageBody(BaseModel):
    content: str


class PipelineEventData(BaseModel):
    type: str  # agent_start, agent_message, output_written, task_complete, error
    agent: str
    content: str
    timestamp: float
    metadata: dict = {}


# --- Session models ---

class SessionCreate(BaseModel):
    title: str = ""
    workspace_id: Optional[str] = None


class SessionUpdate(BaseModel):
    title: Optional[str] = None
    workspace_id: Optional[str] = None
    unset_workspace: bool = False
    pinned: Optional[bool] = None


class SessionResponse(BaseModel):
    id: str
    index: int
    title: str
    created_at: float
    updated_at: float
    workspace_id: Optional[str] = None
    pinned: bool = False


class SessionDetail(SessionResponse):
    events: list[dict] = []
    task_ids: list[str] = []


# --- Workspace models ---

class WorkspaceCreate(BaseModel):
    kind: str   # "local" | "git"
    path: Optional[str] = None  # for kind="local"
    url: Optional[str] = None   # for kind="git"
    name: Optional[str] = None


class WorkspaceResponse(BaseModel):
    id: str
    name: str
    kind: str
    root: str
    origin: Optional[str] = None
    default_branch: str
    added_at: float
    last_used_at: float
    monitoring: dict = {}
    tree_map: str = ""
    key_files_summary: str = ""


class PushBranchBody(BaseModel):
    branch: str
    remote: str = "origin"


class CreatePRBody(BaseModel):
    branch: str
    title: str
    body: str = ""
    base: Optional[str] = None


class SessionEventsBody(BaseModel):
    events: list[dict] = []


# --- Todo models (focus_011 increment 2) ---

class TodoCreate(BaseModel):
    text: str
    status: Optional[str] = "pending"  # pending | in_progress | done


class TodoUpdate(BaseModel):
    text: Optional[str] = None
    status: Optional[str] = None  # pending | in_progress | done


class TodoResponse(BaseModel):
    id: str
    text: str
    status: str
    created_at: float
    updated_at: float
    # Agent-writer fields (Claude-Code-style todos, per_concept_sub_projects §6.5).
    # Optional so pre-existing user-written todos persist without migration.
    content: Optional[str] = None
    active_form: Optional[str] = None
    owner: Optional[str] = None
    sub_project: Optional[str] = None


class TodoItemInput(BaseModel):
    """One todo in the atomic-replace body."""
    content: Optional[str] = None  # imperative; falls back to `text`
    text: Optional[str] = None  # legacy alias for `content`
    active_form: Optional[str] = None  # present-continuous
    status: str = "pending"  # pending | in_progress | done|completed
    id: Optional[str] = None  # pass existing id to preserve created_at
    owner: Optional[str] = None
    sub_project: Optional[str] = None


class TodoReplaceBody(BaseModel):
    """PUT /api/sessions/{id}/todos — atomic full-list replace."""
    todos: list[TodoItemInput]
    owner: Optional[str] = None


# --- Spawn-task chip models (focus_014 increment 2) ---

class ChipCreate(BaseModel):
    title: str
    tldr: str = ""
    prompt: str


class ChipResponse(BaseModel):
    id: str
    title: str
    tldr: str
    prompt: str
    status: str
    created_at: float
    updated_at: float
    accepted_branch: Optional[str] = None
    accepted_session_id: Optional[str] = None
    accepted_worktree: Optional[str] = None


# --- Browser action models ---

class BrowserAction(BaseModel):
    action: str
    params: dict = {}


# --- Scheduler models ---

class ScheduleJobCreate(BaseModel):
    name: str
    trigger: str
    owner: str
    description: str = ""
    action_type: str = "loki_prompt"
    action_payload: dict = {}
    creator: str = "user"
    max_runs: Optional[int] = None
    metadata: dict = {}


class ScheduleJobUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    trigger: Optional[str] = None
    action_payload: Optional[dict] = None
    max_runs: Optional[int] = None
    metadata: Optional[dict] = None
    enabled: Optional[bool] = None


class PromoteDeferBody(BaseModel):
    session_id: str
    defer_index: int
    trigger: str
    name: Optional[str] = None
    action_type: str = "loki_prompt"


class SchedulePreviewBody(BaseModel):
    trigger: str
