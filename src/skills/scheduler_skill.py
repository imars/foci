"""SchedulerSkill — agent-facing API over the Loki JobStore.

This is the opt-in surface that agents and the Loki runtime use to
create, list, cancel, pause, resume, and update scheduled jobs. It's a
thin wrapper: all durability lives in JobStore, all firing lives in
SchedulerEngine. The skill adds:

  - trigger parsing (from raw cron / mini-DSL strings)
  - guardrails (per-owner cap, min interval floor, max generation)
  - ergonomic kwargs (payload vs. raw action_payload)

Agents do NOT receive SchedulerSkill by default. It is registered in
the runtime's skill registry and handed to agents that explicitly
declare they need it.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from src.api.scheduler_bus import (
    get_scheduler_bus,
    make_cancelled,
    make_created,
    make_updated,
)
from src.scheduler.store import Job, JobStore
from src.scheduler.triggers import parse_trigger, TriggerParseError

log = logging.getLogger(__name__)


DEFAULT_PER_OWNER_CAP = 50
DEFAULT_MIN_INTERVAL_SECONDS = 30
MAX_GENERATION = 2


class SchedulerGuardrailError(Exception):
    """Raised when a schedule request violates a guardrail."""


class SchedulerSkill:
    """Opt-in scheduler API for agents and runtime.

    The skill is a facade over JobStore + trigger parsing. Firing is
    handled by SchedulerEngine elsewhere.
    """

    def __init__(
        self,
        store: JobStore,
        per_owner_cap: int = DEFAULT_PER_OWNER_CAP,
        min_interval_seconds: int = DEFAULT_MIN_INTERVAL_SECONDS,
        max_generation: int = MAX_GENERATION,
    ) -> None:
        self.store = store
        self.per_owner_cap = per_owner_cap
        self.min_interval_seconds = min_interval_seconds
        self.max_generation = max_generation

    # ─── Create ──────────────────────────────────────────────────────────

    def schedule(
        self,
        name: str,
        trigger: str,
        owner: str,
        *,
        action_type: str = "loki_prompt",
        action_payload: Optional[Dict[str, Any]] = None,
        creator: str = "user",
        description: str = "",
        max_runs: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        generation: int = 1,
    ) -> Job:
        """Create and persist a scheduled job.

        `trigger` accepts any form parse_trigger() handles: 5-field cron,
        @daily/@hourly/@weekly, 'every Nm', 'at 9am', 'in 5 minutes',
        ISO 8601, etc.

        Raises TriggerParseError for bad trigger strings and
        SchedulerGuardrailError for policy violations.
        """
        if not name:
            raise ValueError("schedule: name is required")
        if not owner:
            raise ValueError("schedule: owner is required")
        if action_type not in ("loki_prompt", "skill", "agent", "shell"):
            raise ValueError(f"schedule: unknown action_type {action_type!r}")

        # Generation guardrail: reject runaway chains.
        if generation > self.max_generation:
            raise SchedulerGuardrailError(
                f"generation {generation} exceeds max {self.max_generation}"
            )

        # Per-owner cap.
        active = self.store.count_active(owner)
        if active >= self.per_owner_cap:
            raise SchedulerGuardrailError(
                f"owner {owner!r} has {active} active jobs "
                f"(cap {self.per_owner_cap})"
            )

        now = int(time.time())
        trig = parse_trigger(trigger, now_unix=now)

        # Min interval floor.
        if trig.kind == "interval":
            seconds = getattr(trig, "seconds", 0)
            if seconds < self.min_interval_seconds:
                raise SchedulerGuardrailError(
                    f"interval {seconds}s below floor "
                    f"{self.min_interval_seconds}s"
                )

        next_ts = trig.next_after(now)
        if next_ts is None:
            raise SchedulerGuardrailError(
                f"trigger {trigger!r} has no future fire time"
            )

        job = Job(
            id="",  # store assigns
            owner=owner,
            creator=creator,
            name=name,
            description=description,
            trigger_type=trig.kind,
            trigger_spec=trig.canonical(),
            next_run_at=next_ts,
            action_type=action_type,
            action_payload=action_payload or {},
            max_runs=max_runs,
            metadata=metadata or {},
            generation=generation,
        )
        inserted = self.store.insert(job)
        log.info(
            "scheduled job %s: owner=%s trigger=%s next=%d",
            inserted.id, owner, trigger, next_ts,
        )
        try:
            get_scheduler_bus().emit(make_created(inserted))
        except Exception:
            log.debug("scheduler bus emit (created) failed", exc_info=True)
        return inserted

    # ─── Read ────────────────────────────────────────────────────────────

    def get(self, job_id: str) -> Optional[Job]:
        return self.store.get(job_id)

    def list(
        self,
        owner: Optional[str] = None,
        enabled: Optional[bool] = None,
        creator: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Job]:
        return self.store.list(
            owner=owner, enabled=enabled, creator=creator, limit=limit
        )

    # ─── Update / control ────────────────────────────────────────────────

    def cancel(self, job_id: str) -> bool:
        """Hard-delete a job. Use pause() to keep the row."""
        existing = self.store.get(job_id)
        ok = self.store.delete(job_id)
        if ok and existing is not None:
            try:
                get_scheduler_bus().emit(make_cancelled(job_id, existing.owner))
            except Exception:
                log.debug("scheduler bus emit (cancelled) failed", exc_info=True)
        return ok

    def pause(self, job_id: str) -> Optional[Job]:
        updated = self.store.update(job_id, enabled=False)
        if updated is not None:
            try:
                get_scheduler_bus().emit(make_updated(updated))
            except Exception:
                log.debug("scheduler bus emit (paused) failed", exc_info=True)
        return updated

    def resume(self, job_id: str) -> Optional[Job]:
        """Re-enable and recompute next_run_at from now."""
        job = self.store.get(job_id)
        if job is None:
            return None
        now = int(time.time())
        try:
            trig = parse_trigger(job.trigger_spec, now_unix=now)
        except TriggerParseError:
            return None
        next_ts = trig.next_after(now)
        if next_ts is None:
            return None
        updated = self.store.update(job_id, enabled=True, next_run_at=next_ts)
        if updated is not None:
            try:
                get_scheduler_bus().emit(make_updated(updated))
            except Exception:
                log.debug("scheduler bus emit (resumed) failed", exc_info=True)
        return updated

    def update(
        self,
        job_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        trigger: Optional[str] = None,
        action_payload: Optional[Dict[str, Any]] = None,
        max_runs: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Job]:
        """Update mutable fields. Changing `trigger` re-parses and
        recomputes next_run_at.
        """
        updates: Dict[str, Any] = {}
        if name is not None:
            updates["name"] = name
        if description is not None:
            updates["description"] = description
        if action_payload is not None:
            updates["action_payload"] = action_payload
        if max_runs is not None:
            updates["max_runs"] = max_runs
        if metadata is not None:
            updates["metadata"] = metadata
        if trigger is not None:
            now = int(time.time())
            trig = parse_trigger(trigger, now_unix=now)
            next_ts = trig.next_after(now)
            if next_ts is None:
                raise SchedulerGuardrailError(
                    f"trigger {trigger!r} has no future fire time"
                )
            updates["trigger_type"] = trig.kind
            updates["trigger_spec"] = trig.canonical()
            updates["next_run_at"] = next_ts
        updated = self.store.update(job_id, **updates) if updates else self.store.get(job_id)
        if updated is not None and updates:
            try:
                get_scheduler_bus().emit(make_updated(updated))
            except Exception:
                log.debug("scheduler bus emit (updated) failed", exc_info=True)
        return updated
