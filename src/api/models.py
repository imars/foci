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


class SessionUpdate(BaseModel):
    title: Optional[str] = None


class SessionResponse(BaseModel):
    id: str
    index: int
    title: str
    created_at: float
    updated_at: float


class SessionDetail(SessionResponse):
    events: list[dict] = []
    task_ids: list[str] = []


class SessionEventsBody(BaseModel):
    events: list[dict] = []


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
