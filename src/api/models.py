"""Pydantic models for the Foci API."""
from pydantic import BaseModel
from typing import Optional


class TaskSubmission(BaseModel):
    prompt: str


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
