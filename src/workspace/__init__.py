"""Workspace — registered target codebases Loki can edit, push, and monitor.

A workspace is a git repo on disk (either a user-supplied path or one Loki
cloned from a URL). Sessions bind to a workspace to route every task's
pipeline edits into that codebase instead of Loki's own source tree.
"""
from src.workspace.workspace_store import (
    Workspace,
    WorkspaceStore,
    get_workspace_store,
)
from src.workspace.workspace_session import WorkspaceSession

__all__ = [
    "Workspace",
    "WorkspaceStore",
    "get_workspace_store",
    "WorkspaceSession",
]
