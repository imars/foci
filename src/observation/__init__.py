# src/observation/__init__.py
"""Unified observation log for Foci's self-improvement loop.

Milestone 0 — see docs/design/self_improvement_loop.md §8. This package
is plumbing: layers write structured records; no miner, no promotion, no
behaviour change. The writer is intentionally defensive — any failure
inside `record()` is swallowed so the hot path is never broken by
logging.
"""
from .call_context import call_context, get_call_context, get_usage_accumulator
from .schema import (
    EventType,
    Layer,
    Observation,
    ObservationWriter,
    SCHEMA_VERSION,
    get_writer,
    prompt_shape_hash,
    record,
    reset_default_writer,
    set_default_writer,
    utcnow,
)

__all__ = [
    "EventType",
    "Layer",
    "Observation",
    "ObservationWriter",
    "SCHEMA_VERSION",
    "call_context",
    "get_call_context",
    "get_usage_accumulator",
    "get_writer",
    "prompt_shape_hash",
    "record",
    "reset_default_writer",
    "set_default_writer",
    "utcnow",
]
