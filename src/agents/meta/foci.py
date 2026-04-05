# src/agents/meta/__init__.py
"""
Foci public facade - thin re-export (backward compatible with main.py)
"""
from .focus_model import Focus
from .foci_agent import FociAgent

__all__ = ["Focus", "FociAgent"]