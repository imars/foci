"""Shared AgentState TypedDict — used by all agents + runtime (prevents circular imports)"""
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
    focus_manifest: Dict[str, Any]  # for success_prompt, focus_prompt, etc.ß