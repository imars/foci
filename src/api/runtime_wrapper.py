"""EventEmittingRuntime — wraps PARuntime nodes with SSE event emission + Loki orchestration.

Phase 0 refactor: non-blocking Loki + per-task state isolation.
- Pipeline runs in background (asyncio.create_task), user chat never blocks.
- Per-task TaskContext replaces singleton _current_bus/_current_task_id.
- Message interjection queue lets users send messages during pipeline execution.
- Loki checks interjections between node transitions.
"""
import asyncio
import hashlib
import time
import threading
import traceback as _tb
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple

import re as _re

from src.runtime.pa_runtime import PARuntime
from src.api.events import PipelineEvent, TaskEventBus, create_bus, remove_bus, _buses
from src.api.loki_planner import plan as loki_plan, LokiActionPlan
# Intent classification — single source of truth (replaces the
# cross-module private imports this file used to do against
# `loki_planner` for `_wants_*` helpers and AFFIRMATION_PHRASES).
from src.api.intent import (
    AFFIRMATION_PHRASES as _PLANNER_AFFIRMATION_PHRASES,
    classify as classify_intent,
    escalate_runtime_wants_build,
    llm_escalation_enabled,
)
from src.scheduler.engine import SchedulerEngine
from src.scheduler.store import JobStore
from src.skills.scheduler_skill import SchedulerSkill
from src.skills.slug_tokens import slugs_share_tokens
from src.observation import EventType, Layer, call_context, record as _obs_record


def _extract_uid(task: str) -> str | None:
    """Extract a message UID (numeric) from a task string."""
    m = _re.search(r'\b(?:uid|message|msg)\s*#?\s*(\d+)', task, _re.IGNORECASE)
    if m:
        return m.group(1)
    # Fallback: any standalone number that looks like a UID
    m = _re.search(r'\b(\d{1,8})\b', task)
    return m.group(1) if m else None


# Intent-classification regexes (build keyword set, iterative keyword
# set, notification phrasing, suggestion patterns, vague targets,
# greeting opener, concrete target, discussion gate primitives) used to
# live here. They moved to ``src.api.intent`` in the consolidation
# refactor — call sites in this module use ``classify_intent(prompt)``
# and read the resulting ``IntentResult.runtime_wants_build()`` /
# ``.is_discussion_question`` etc. directly. ``_PHANTOM_COMPLETION_*``
# below is intentionally excluded — that's reply analysis, not user
# intent, and stays here.


# ── Plan-review gate brief augmentation ─────────────────────────────────────
# When the user confirms an existing chat plan ("yes" / "build it" after the
# gate fired in a prior turn), the runtime appends the loki-owned todos to
# the pipeline_query so the architect sees the actually-discussed remediations
# instead of just the bare confirmation phrase. Extracted from the run_task
# orchestration path so it can be unit-tested without spinning up a runtime.

def _augment_brief_with_todos(base_query: str, todos: list) -> str:
    """Build a pipeline brief that leads with the approved plan.

    Returns ``base_query`` unchanged when ``todos`` has no usable content
    items. Otherwise the plan is the primary brief — the architect/coder
    sees the numbered remediations FIRST, with ``base_query`` demoted to
    a trailing one-line context note. Without this ordering, an
    ambiguous lead like "build from the plan" routed via
    ``_resolve_pipeline_query`` overwhelms the todo list and small local
    models latch onto the literal phrase (observed: a 3.2B coder built
    a "house construction plan visualizer" instead of touching the
    researcher temperature). The gate's job is to make the todos
    authoritative; the brief shape has to match.

    Skips entries with empty / whitespace-only content. Each todo's
    ``content`` (or legacy ``text``) is rendered; ``status`` and other
    fields are stripped — the architect cares about WHAT to do, not
    where we were in tracking it.
    """
    if not todos:
        return base_query
    contents = []
    for t in todos:
        if not isinstance(t, dict):
            continue
        content = (t.get("content") or t.get("text") or "").strip()
        if content:
            contents.append(content)
    if not contents:
        return base_query
    # Number AFTER filtering so blanks don't leave gaps in the list.
    todo_lines = [f"{i}. {c}" for i, c in enumerate(contents, start=1)]
    base_clean = (base_query or "").strip()
    # Skip the trailing context entirely when base_query is empty or just
    # an affirmation — adding "(Original prompt: 'yes')" is noise. The
    # canonical affirmation list lives in loki_planner so the regex
    # detector and this exact-match check stay in sync.
    suffix = ""
    if base_clean and base_clean.lower() not in _PLANNER_AFFIRMATION_PHRASES:
        suffix = (
            f"\n\n(Original chat prompt that approved this plan: "
            f"{base_clean!r})"
        )
    return (
        "Execute the following plan (approved by the user via the "
        "plan-review gate). The numbered items are the deliverables; "
        "treat them as the primary brief:\n\n"
        + "\n".join(todo_lines)
        + suffix
    )


# ── Phantom-completion guard ────────────────────────────────────────────────
# T7 regression (2026-04-19, equation-editor E2E): the planner emitted
# `reply="Fixed! The file now wraps raw input..."` with run_pipeline=False
# and actions=[] after a detailed bug report. No pipeline ran; the claim
# was fabricated whole-cloth. The build-outcomes guard can't catch this
# because it only fires after real build attempts — a turn that never
# dispatches looks like legitimate chat from its point of view. This
# module-level detector closes that gap at the planner→reply boundary.

_PHANTOM_COMPLETION_OPENERS = {
    "fixed", "updated", "done", "completed", "complete",
    "resolved", "patched", "applied", "implemented",
    "modified", "changed", "edited", "rewritten", "reverted",
    "added",
}

# Opening phrases (matched against the first ~160 chars of the reply).
# Cover the common "I've verbed" and "the <thing> now verbs" patterns
# the planner falls into when it hallucinates a completed edit.
_PHANTOM_COMPLETION_PHRASES = (
    "i've fixed", "i have fixed",
    "i've updated", "i have updated",
    "i've changed", "i have changed",
    "i've added", "i have added",
    "i've modified", "i have modified",
    "i've rewritten", "i have rewritten",
    "i've patched", "i have patched",
    "the file now", "the code now", "the app now",
    "now wraps", "now handles", "now uses",
)

# The user's prompt must look like a change/fix directive. Without this
# guard, a "done!" reply to "are we done?" would trip the detector.
_CHANGE_DIRECTIVE_RE = _re.compile(
    r"\b(fix|update|change|edit|modify|swap|replace|revert|undo|"
    r"patch|rewrite|remove|delete|implement|migrate|refactor|"
    r"debug|repair|tweak)\b",
    _re.IGNORECASE,
)


def _detect_phantom_completion(plan_reply: str,
                               plan_run_pipeline: bool,
                               plan_actions: List[Dict[str, Any]],
                               user_prompt: str) -> bool:
    """Return True when the planner claims completion with no dispatch.

    All three conditions must hold (conservative by design):
      1. No dispatch: ``run_pipeline`` is False AND ``actions`` is empty.
      2. Reply opens affirmatively: first word is in
         :data:`_PHANTOM_COMPLETION_OPENERS` OR a phrase from
         :data:`_PHANTOM_COMPLETION_PHRASES` appears in the first
         ~160 chars.
      3. User prompt contains a change directive (fix/update/change/
         edit/…). A pure conversational ask ("are we done?") lacks
         this so it can't trip the detector.
    """
    if plan_run_pipeline or plan_actions:
        return False
    reply = (plan_reply or "").strip()
    if not reply:
        return False
    head_lower = reply[:160].lower()
    tokens = reply.split(None, 1)
    first = tokens[0].rstrip("!.,:;\"'").lower() if tokens else ""
    opens_affirm = first in _PHANTOM_COMPLETION_OPENERS
    has_phrase = any(p in head_lower for p in _PHANTOM_COMPLETION_PHRASES)
    if not (opens_affirm or has_phrase):
        return False
    return bool(_CHANGE_DIRECTIVE_RE.search(user_prompt or ""))


_PHANTOM_COMPLETION_REPLY = (
    "⚠️ I almost told you that was fixed — but no pipeline ran and "
    "no file was modified, so that claim would have been a "
    "hallucination. Tell me to retry and I'll dispatch the build "
    "pipeline this time."
)


# ── L1 intent-classifier disagreement logger ────────────────────────────────
# Mechanism 1 of the L1 intent self-improvement plan
# (feedback_intent_classification_living_artifact.md). Whenever the runtime
# regex's `_wants_build` verdict differs from the planner LLM's raw
# `run_pipeline` choice, emit a structured signal carrying both verdicts and
# every atomic intent feature we can derive from existing detectors. Over
# time the accumulated signals become input for regex tightening — same
# pattern the ARC self-sustainment loop uses.

# Per-signal prompt-length cap. The signal bus retains AgentSignals in
# memory until triage drains them; a multi-MB user prompt × thousands of
# disagreements would grow that list unboundedly. 2000 chars is well past
# the practical readability ceiling for triage and the atomic intent
# breakdown carries the load-bearing payload anyway.
_DISAGREEMENT_PROMPT_CAP = 2000

def _intent_signals_breakdown(text: str) -> Dict[str, bool]:
    """Compute a structured breakdown of every L1 intent atomic feature.

    Reuses the existing module-level detectors / regexes (here and in
    loki_planner) so the breakdown can't drift away from what the runtime
    actually checks. Pure observability — no behavioral coupling. Defensive
    against missing imports so a refactor in loki_planner can never break
    the chat path through this helper.

    `has_prior_build` is NOT a parameter here on purpose: the runtime
    regex's gating on prior-build is already captured separately in
    the signal's `context.has_prior_build` field. This helper records
    raw atomic signals so triage can decide whether the gating made
    sense in retrospect.
    """
    if text is None:
        text = ""

    # Single source of truth for atomic intent signals — same regexes
    # the planner reads. The disagreement signal mirrors the
    # classifier's reasoning, not a parallel one.
    intent = classify_intent(text)

    return {
        "has_writer_verb": bool(intent.has_writer_verb),
        "has_build_phrase": bool(intent.has_build_phrase),
        "has_build_keyword": bool(intent.has_build_keyword),
        "has_iterative_keyword": bool(intent.has_iterative_keyword),
        "has_affirmation": bool(intent.has_affirmation),
        "has_schedule_phrase": bool(intent.has_schedule_phrase),
        "has_audit_phrase": bool(intent.has_audit_phrase),
        "has_diagnostic_phrase": bool(intent.has_diagnostic_phrase),
        "has_notification_phrase": bool(intent.has_notification_phrase),
        "is_lone_greeting": bool(intent.is_lone_greeting),
        "is_polite_imperative": bool(intent.is_polite_imperative),
        "is_discussion_question": bool(intent.is_discussion_question),
        "is_suggestion_seeking": bool(intent.is_suggestion_seeking),
        "is_vague_target": bool(intent.is_vague_target),
        "is_about_existing_prose": bool(intent.is_about_existing_prose),
    }


def _emit_regex_intent_disagreement(prompt: str,
                                    has_prior_build: bool,
                                    regex_verdict: bool,
                                    llm_verdict: Optional[bool]) -> None:
    """Emit a `regex_intent_disagreement` signal when verdicts differ.

    Defensive: any failure in the signal-bus path is swallowed — the chat
    path must never break because observability hit a snag. Mirrors the
    `_emit_planner_timing` try/except shape in loki_planner.
    """
    # `None` means the LLM's raw choice was never captured (e.g. a synthetic
    # plan constructed outside _parse_plan). Treat as "unknown" → no signal.
    if llm_verdict is None:
        return
    if bool(regex_verdict) == bool(llm_verdict):
        return
    try:
        from src.runtime.signal_bus import get_signal_bus
        from src.types.signals import AgentSignal
        intent_signals = _intent_signals_breakdown(prompt)
        # Cap stored prompt to keep the in-memory signal bus bounded
        # under prolonged disagreement traffic. The atomic intent
        # breakdown is the load-bearing payload; the prompt is for
        # human-readable triage, where 2000 chars is well past the
        # practical readability ceiling.
        prompt_for_storage = (prompt or "")[:_DISAGREEMENT_PROMPT_CAP]
        truncated = bool(prompt) and len(prompt) > _DISAGREEMENT_PROMPT_CAP
        get_signal_bus().emit(AgentSignal(
            signal_type="regex_intent_disagreement",
            severity="low",
            source_agent="loki",
            title=(
                f"regex={regex_verdict} llm={llm_verdict}: "
                f"{(prompt or '')[:60]}"
            ),
            description=(
                f"Runtime regex would force_dispatch={regex_verdict}; "
                f"planner LLM chose run_pipeline={llm_verdict}. "
                f"Prompt: {prompt_for_storage!r}"
                f"{' [truncated]' if truncated else ''}"
            ),
            context={
                "prompt": prompt_for_storage,
                "prompt_truncated": truncated,
                "has_prior_build": bool(has_prior_build),
                "regex_verdict": bool(regex_verdict),
                "llm_verdict": bool(llm_verdict),
                "intent_signals": intent_signals,
            },
        ))
    except Exception as exc:
        print(f"⚠️ [Loki] regex/LLM disagreement signal emit failed: {exc}")


@dataclass
class PermissionRequest:
    """A pending interactive permission ask (focus_017 inc.1).

    Queued onto TaskContext.permission_queue by permissions.enforce()
    when the policy resolves to ASK and no pre-ack or session-cached
    decision is present. The API endpoint POST
    /api/tasks/{task_id}/permissions/{req_id}/decide sets `decision`
    and fires the event; the blocked enforce() call wakes up and
    proceeds (allow) or raises (deny).
    """
    id: str
    skill: str
    action: str
    proactivity: int
    created_at: float
    event: "threading.Event" = field(default_factory=lambda: threading.Event())
    decision: Optional[str] = None  # 'allow' | 'deny' | None
    remember: bool = False


@dataclass
class TaskContext:
    """Per-task isolation: each running pipeline gets its own bus, cancel flag, and message queue."""
    bus: TaskEventBus
    task_id: str
    session_id: Optional[str] = None
    cancelled: bool = False
    message_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    # Synchronous event log — _emit_to_ctx appends here directly (no
    # async deferral) so the finally-block persistence always sees all
    # events, even ones scheduled via call_soon_threadsafe that haven't
    # landed in the bus buffer yet.
    event_log: list = field(default_factory=list)
    # Chapter tracking (focus_011 increment 3): last phase emitted, and
    # whether a tester verify has happened (so a subsequent coder becomes
    # a 'refine' chapter instead of 'build').
    last_phase: Optional[str] = None
    seen_verify: bool = False
    # Plan-approval gate (focus_013 inc.3): set by POST /api/tasks/{id}/plan/approve
    # when the user acks the surfaced plan. The pipeline waits on this
    # Event inside architect_node only when the feature flag is on and
    # proactivity <= 1. Defaults to a lazily-created threading.Event.
    plan_approved: "threading.Event" = field(default_factory=lambda: threading.Event())
    plan_timeout: bool = False
    # Interactive permission-request queue (focus_017 inc.1). Populated
    # by permissions.enforce() when the policy resolves to ASK. The API
    # layer exposes this through /api/tasks/{id}/permissions; the UI
    # surfaces a PermissionPrompt banner per pending request.
    permission_queue: List["PermissionRequest"] = field(default_factory=list)


class EventEmittingRuntime(PARuntime):
    """PARuntime subclass that emits pipeline events for SSE streaming.

    Loki orchestrates all prompts: decides whether to chat, dispatch agents,
    or run the full pipeline. The !focus escape hatch bypasses Loki and
    dispatches the pipeline directly.

    Phase 0: Non-blocking. Pipeline runs in background, Loki stays responsive.
    """

    def __init__(self, mode: str = "pa"):
        super().__init__(mode=mode)
        # Per-task state (replaces old singleton _current_bus/_current_task_id)
        self._task_contexts: Dict[str, TaskContext] = {}
        # Restore persisted proactivity (survives server restarts)
        try:
            from src.memory.session_store import get_session_store
            self._proactivity = int(get_session_store().get_setting("proactivity", 1))
        except Exception:
            self._proactivity = 1
        # Thread-local storage for current task_id (used by node overrides)
        self._thread_task_id: threading.local = threading.local()
        # Lock for task context access
        self._ctx_lock: threading.Lock = threading.Lock()

        # Per-session asyncio locks for run_task serialization. Two
        # concurrent run_task calls for the same session_id would
        # otherwise interleave reads/writes against session-scoped
        # SimpleMemory keys (loki_history, loki_plan_review_active,
        # loki_build_outcomes, …). The plan-review gate makes this
        # user-visible: both turns can read flag=True and dispatch the
        # pipeline twice on a single confirmation. Sessionless calls
        # are not locked — there's no shared state to protect.
        self._session_locks: Dict[str, asyncio.Lock] = {}

        # Scheduler: durable cron/interval/one-shot job store + tick engine.
        # Instantiated here but NOT started — server.py starts/stops around
        # the event loop lifespan so the engine has a running loop.
        self._job_store = JobStore()
        self._scheduler_skill = SchedulerSkill(self._job_store)
        self._scheduler_engine = SchedulerEngine(self._job_store, self)
        # Opt-in skill registry. Agents that want the scheduler ask for it
        # by name via get_skill("scheduler"). Not handed out by default.
        self._skills: Dict[str, Any] = {"scheduler": self._scheduler_skill}

        # Phase 3 — wire the developer node's UI streaming hook. PA
        # Runtime's `developer_node` reads `self.developer_stream_fn`
        # (set here, None on bare PARuntime) and uses it to drive
        # `developer.send_stream(...)` chunks through the existing
        # PR #275 `partial_message` event channel. Same wire format
        # `loki_planner` uses today; UI side
        # (`PipelineLog.svelte`) coalesces chunks by `stream_id`
        # without changing.
        #
        # `chunk_text=lambda c: c.text` — `DeveloperAgent.send_stream`
        # yields `Chunk` dataclasses with a `.text` field, not the
        # `.content` LangChain message chunks expose. Caller-specific
        # extractor; the helper's default (`getattr(c, "content", None)
        # or str(c)`) would fall through to `str(c)` and emit the
        # repr instead of the text.
        async def _developer_stream_fn(chunk_iter):
            return await self._emit_partial_tokens_async(
                chunk_iter,
                agent="developer",
                chunk_text=lambda c: c.text,
            )
        self.developer_stream_fn = _developer_stream_fn

    @property
    def proactivity(self) -> int:
        return self._proactivity

    @proactivity.setter
    def proactivity(self, value: int) -> None:
        self._proactivity = max(0, min(3, value))
        # Persist so it survives server restarts
        try:
            from src.memory.session_store import get_session_store
            get_session_store().set_setting("proactivity", self._proactivity)
        except Exception:
            pass

    # === Backward-compatible properties for server.py ===
    @property
    def _active_tasks(self) -> dict:
        """Backward compat: server.py checks this for cancel endpoint."""
        return {tid: ctx.bus for tid, ctx in self._task_contexts.items()}

    @property
    def _current_task_id(self) -> Optional[str]:
        """Most recently added task ID (used by cancel endpoint fallback)."""
        if self._task_contexts:
            return list(self._task_contexts.keys())[-1]
        return None

    def cancel(self, task_id: Optional[str] = None) -> None:
        """Signal a running pipeline to stop at the next node transition."""
        with self._ctx_lock:
            if task_id and task_id in self._task_contexts:
                self._task_contexts[task_id].cancelled = True
            else:
                # Cancel all
                for ctx in self._task_contexts.values():
                    ctx.cancelled = True

    # === Skill registry (opt-in, used by the scheduler engine) ===

    def get_skill(self, name: str) -> Any:
        """Look up a registered skill by name. Returns None if not found."""
        return self._skills.get(name)

    def register_skill(self, name: str, skill: Any) -> None:
        self._skills[name] = skill

    @property
    def scheduler(self) -> SchedulerSkill:
        """Convenience accessor for the SchedulerSkill singleton."""
        return self._scheduler_skill

    # === Scheduler lifecycle ===

    def start_scheduler(self) -> None:
        """Start the tick loop. Must be called from within a running event loop."""
        self._scheduler_engine.start()

    async def stop_scheduler(self) -> None:
        """Stop the tick loop and close the job store."""
        await self._scheduler_engine.stop()
        self._job_store.close()

    # === Schedule intent application ===

    def _apply_schedule_intent(
        self,
        schedule: Dict[str, Any],
        session_id: Optional[str],
        user_prompt: str,
    ):
        """Turn a Loki schedule intent dict into a scheduled job.

        The plan.schedule field is free-form (parsed from LLM JSON) so we
        pull fields defensively and fall back to the raw user prompt for
        the payload if the LLM didn't provide one.
        """
        name = str(schedule.get("name") or "scheduled task").strip()[:100]
        trigger = str(schedule.get("trigger") or "").strip()
        if not trigger:
            raise ValueError("schedule.trigger is required")
        action_type = str(schedule.get("action_type") or "loki_prompt")
        payload = schedule.get("action_payload") or {}
        if not isinstance(payload, dict):
            payload = {}
        if action_type == "loki_prompt" and not payload.get("prompt"):
            payload["prompt"] = user_prompt
        description = str(schedule.get("description") or "")[:500]
        owner = session_id or "system"
        return self._scheduler_skill.schedule(
            name=name,
            trigger=trigger,
            owner=owner,
            description=description,
            action_type=action_type,
            action_payload=payload,
            creator="loki",
        )

    def promote_defer_to_schedule(
        self,
        session_id: str,
        defer_index: int,
        trigger: str,
        *,
        name: Optional[str] = None,
        action_type: str = "loki_prompt",
    ):
        """Promote a backlog defer entry into a scheduled job.

        Pulls entry `defer_index` out of loki_deferred (memory, per
        session), turns it into a scheduled job whose payload prompt is
        the defer entry's "task" (prefixed with the agent name for
        routing), then removes the entry from the backlog so it isn't
        shown twice. Raises IndexError if the slot is empty.
        """
        mem = self._get_memory()
        key = self._ctx_key("loki_deferred", session_id)
        deferred: List[Dict[str, Any]] = mem.get(key, []) or []
        if defer_index < 0 or defer_index >= len(deferred):
            raise IndexError(
                f"defer_index {defer_index} out of range "
                f"(session has {len(deferred)} entries)"
            )
        entry = deferred[defer_index]
        agent = str(entry.get("agent") or "").strip()
        task = str(entry.get("task") or "").strip()
        if not task:
            raise ValueError("defer entry has no 'task' field to promote")
        # Build a prompt that re-routes through Loki; the agent hint lets
        # Loki dispatch appropriately when the scheduled fire happens.
        payload_prompt = f"{agent}: {task}" if agent else task
        job = self._scheduler_skill.schedule(
            name=name or (task[:60] if task else "promoted defer"),
            trigger=trigger,
            owner=session_id,
            description=f"promoted from defer #{defer_index}",
            action_type=action_type,
            action_payload={"prompt": payload_prompt},
            creator="loki",
        )
        # Drop the promoted entry from the backlog.
        deferred.pop(defer_index)
        mem.set(key, deferred)
        return job

    # === Agent dispatch (scheduler-side stub) ===

    async def dispatch_agent(
        self,
        agent_name: str,
        prompt: str,
        session_id: Optional[str] = None,
        creator: Optional[str] = None,
        generation: int = 1,
    ) -> Optional[str]:
        """Dispatch a specific agent with a prompt.

        Used by scheduled jobs with action_type='agent'. Known agents
        get a direct-dispatch branch (they own a multi-step workflow
        that Loki's planner can't route correctly). Unknown agents fall
        through to run_task, where Loki's planner will attempt routing.
        """
        if agent_name == "publisher":
            return await self._dispatch_publisher(
                prompt,
                session_id=session_id,
                creator=creator,
                generation=generation,
            )
        framed = f"[scheduled via {creator or 'scheduler'}] {agent_name}: {prompt}"
        return await self.run_task(
            framed,
            session_id=session_id,
            creator=creator,
            generation=generation,
        )

    async def _dispatch_publisher(
        self,
        prompt: str,
        *,
        session_id: Optional[str] = None,
        creator: Optional[str] = None,
        generation: int = 1,
    ) -> str:
        """Direct-dispatch branch for the publisher agent.

        Skips Loki's planner entirely: the publisher owns the full
        daily-dispatch workflow (research → draft → write frontmatter
        files → npm build → deploy). The scheduler calls this for
        jobs with action_type='agent', agent='publisher'.

        Returns the task_id so the UI/scheduler can pivot to the
        task's event stream.
        """
        import asyncio as _asyncio
        from pathlib import Path as _Path
        from src.agents.publisher import PublisherAgent

        task_id = self._make_task_id(prompt)
        ctx = self._setup_bus(task_id, session_id=session_id)

        # Structured "⏰ fired by scheduler" badge, matching run_task.
        if creator and creator.startswith("scheduler:"):
            fired_job_id = creator.split(":", 1)[1]
            fired_job = self._scheduler_skill.get(fired_job_id)
            self._emit_to_ctx(
                ctx, "scheduler_fired", agent="scheduler",
                content=(
                    f"⏰ Fired by scheduled job "
                    f"{fired_job.name if fired_job else fired_job_id[:8]}"
                ),
                job_id=fired_job_id,
                job_name=(fired_job.name if fired_job else ""),
                generation=generation,
            )

        self._emit_to_ctx(ctx, "agent_start", agent="publisher",
                          content="Publisher: drafting daily dispatch…")
        task_start = time.time()

        def _emit(level: str, message: str) -> None:
            event_type = "error" if level == "error" else "agent_message"
            self._emit_to_ctx(ctx, event_type, agent="publisher",
                              content=message, level=level)

        # Resolve repo root from the working directory Loki was started
        # from. The scheduler jobs already assume this is /foci, so we
        # reuse self._project_root when available, else Path.cwd().
        repo_root = getattr(self, "_project_root", None) or _Path.cwd()

        agent = PublisherAgent(repo_root=_Path(repo_root))
        # Run the (mostly-blocking) publisher workflow off the event
        # loop so the scheduler tick isn't pinned on npm/git/deploy.
        loop = _asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None, lambda: agent.run(prompt, emit=_emit)
            )
        except Exception as e:
            self._emit_to_ctx(ctx, "error", agent="publisher", content=str(e))
            self._record_task(task_id, prompt, "failed",
                              "publisher", task_start)
            if ctx and ctx.bus:
                ctx.bus.close()
            return task_id

        success = bool(result.deploy_ok)
        summary = (
            f"📰 wrote {len(result.written)} file(s); "
            f"build_ok={result.build_ok} deploy_ok={result.deploy_ok}"
        )
        if result.errors:
            summary += "\n⚠️ " + "; ".join(result.errors)
        self._emit_to_ctx(
            ctx, "task_complete", agent="system",
            content=summary, success=success, task_id=task_id,
            written=result.written,
            build_ok=result.build_ok,
            deploy_ok=result.deploy_ok,
        )
        self._record_task(
            task_id, prompt,
            "complete" if success else "failed",
            "publisher", task_start,
        )
        if ctx and ctx.bus:
            ctx.bus.close()
        return task_id

    def _get_current_ctx(self) -> Optional[TaskContext]:
        """Get the TaskContext for the current thread's pipeline."""
        tid = getattr(self._thread_task_id, "value", None)
        if tid:
            return self._task_contexts.get(tid)
        return None

    def _check_cancelled(self, state: Dict[str, Any]) -> bool:
        ctx = self._get_current_ctx()
        if ctx and ctx.cancelled:
            self._emit_to_ctx(ctx, "error", agent="system", content="Pipeline cancelled by user.")
            state["next_role"] = "END"
            return True
        return False

    def _emit_to_ctx(self, ctx: TaskContext, event_type: str, agent: str = "",
                     content: str = "", **metadata) -> None:
        """Emit event to a specific task's bus + sync log."""
        if not ctx:
            return
        ts = time.time()
        evt = PipelineEvent(
            event_type=event_type,
            agent=agent,
            content=content,
            timestamp=ts,
            metadata=metadata,
        )
        if ctx.bus:
            ctx.bus.emit(evt)
        # Sync append — always visible to finally-block persistence,
        # unlike the bus buffer which defers via call_soon_threadsafe.
        ctx.event_log.append({
            "event_type": event_type,
            "agent": agent,
            "content": content,
            "timestamp": ts,
            "metadata": metadata,
        })
        # Pipeline hooks (focus_013 inc.1) — fire-and-forget, bounded
        # timeout, no AgentState mutation. Wrapped in try so a broken
        # hook config never breaks event emission.
        try:
            from src.runtime.hooks import maybe_dispatch_from_event
            maybe_dispatch_from_event(
                event_type=event_type, agent=agent, metadata=metadata,
                task_id=ctx.task_id, session_id=ctx.session_id,
            )
        except Exception:  # noqa: BLE001
            pass
        # Chip completion auto-transition (focus_015 inc.4). When a
        # spawned session's pipeline reports task_complete, consult its
        # parent_chip_ref and transition the parent chip to completed
        # (or failed on non-success). Never blocks — pure best-effort.
        if event_type == "task_complete" and ctx.session_id:
            try:
                self._maybe_transition_parent_chip(ctx.session_id, metadata)
            except Exception:
                pass
            # Heimdall M0: if the session originated from a channel
            # (webhook stashed `session:<sid>:channel` metadata), close
            # the loop by posting the final reply back through the
            # channel adapter. Best-effort; never blocks task teardown.
            try:
                self._maybe_reply_to_channel(ctx.session_id, content, metadata)
            except Exception:
                pass

    # --- Interactive permission prompt (focus_017 inc.1+2) ---

    # Configurable timeout for a user reply. Per-request; matches the
    # plan-approval gate's timeout_s pattern.
    PERMISSION_PROMPT_TIMEOUT_S = 120.0

    def _current_permission_ctx(self) -> Optional[TaskContext]:
        """Locate the TaskContext for the thread issuing the current ask.

        Reuses the existing thread-local mapping set up when a pipeline
        invokes a node. When no thread-local context is available (e.g.
        tests, out-of-pipeline skill calls) returns None — the caller
        treats that as 'no provider' and falls through to default deny.
        """
        return self._get_current_ctx()

    def install_permission_prompt_provider(self) -> None:
        """Install the permissions.prompt_provider that queues requests
        onto the active task's context and blocks on a reply."""
        from src.skills import permissions as perm
        import uuid as _uuid

        def _provider(skill: str, action: str, proactivity: int) -> Optional[str]:
            ctx = self._current_permission_ctx()
            if ctx is None:
                return None
            req = PermissionRequest(
                id=_uuid.uuid4().hex[:8],
                skill=skill,
                action=action,
                proactivity=proactivity,
                created_at=time.time(),
            )
            ctx.permission_queue.append(req)
            # Emit an event so the UI knows a prompt is pending.
            self._emit_to_ctx(
                ctx, "permission_pending", agent="system",
                content=f"{skill}.{action}",
                skill=skill, action=action,
                proactivity=proactivity, request_id=req.id,
            )
            acked = req.event.wait(timeout=self.PERMISSION_PROMPT_TIMEOUT_S)
            # Drop the request from the queue regardless of outcome.
            try:
                ctx.permission_queue.remove(req)
            except ValueError:
                pass
            if not acked or req.decision is None:
                return None
            # Emit resolution for audit.
            self._emit_to_ctx(
                ctx, "permission_resolved", agent="system",
                content=req.decision,
                skill=skill, action=action,
                request_id=req.id, remember=bool(req.remember),
            )
            if req.remember and ctx.session_id:
                try:
                    from src.memory.session_store import get_session_store
                    get_session_store().set_permission_decision(
                        ctx.session_id, skill, action, req.decision)
                except Exception:
                    pass
            return req.decision

        perm.set_prompt_provider(_provider)

    def _maybe_transition_parent_chip(self, spawned_session_id: str,
                                       metadata: Dict[str, Any]) -> None:
        from src.memory.session_store import get_session_store
        store = get_session_store()
        ref = store.get_parent_chip_ref(spawned_session_id)
        if not ref:
            return
        parent_sid = ref.get("session_id")
        chip_id = ref.get("chip_id")
        if not parent_sid or not chip_id:
            return
        succeeded = bool(metadata.get("success", True))
        if succeeded:
            store.mark_chip_completed(parent_sid, chip_id)
        else:
            store.mark_chip_failed(parent_sid, chip_id)

    def _maybe_reply_to_channel(self, session_id: str,
                                 content: str,
                                 metadata: Dict[str, Any]) -> None:
        """If the session has Heimdall channel metadata, send the
        task's final reply back through the channel adapter.

        Closes the M0 round-trip for Telegram (and any future adapter
        that stashes the same shape): the webhook writes
        `session:<sid>:channel = {channel, thread_id,
        reply_to_message_id}` when it spawns the task; task_complete
        reads it here and posts the reply.

        `content` is the task_complete event's body (the final reply);
        `metadata` is currently unused but kept on the signature for
        future per-channel flags (e.g. a `suppress_reply` hint set by
        an agent). No-op for sessions that didn't come from a channel
        (e.g. web-UI tasks), sessions whose metadata names a channel
        the registry doesn't know, and sessions where the reply body
        is empty. Errors are swallowed — this path must not block
        pipeline teardown or mask the original task result.
        """
        body = str(content or "").strip()
        if not body:
            return
        from src.memory.session_store import get_session_store
        store = get_session_store()
        meta = store.get_setting(f"session:{session_id}:channel")
        if not isinstance(meta, dict):
            return
        channel = str(meta.get("channel") or "")
        target = str(meta.get("thread_id") or "")
        if not channel or not target:
            return
        reply_to = meta.get("reply_to_message_id") or None

        from src.channels.registry import get_channel_registry
        adapter = get_channel_registry().get_adapter(channel)
        if adapter is None:
            return

        # adapter.send is async. Schedule onto the running loop; fall
        # back to a dedicated worker if we're on a thread without one
        # (pipeline background threads), matching the ergonomics of
        # TelegramSkill.send's sync wrapper.
        import asyncio

        async def _do_send():
            try:
                result = await adapter.send(
                    target=target, content=body,
                    reply_to_message_id=(str(reply_to) if reply_to else None),
                )
                if not getattr(result, "ok", False):
                    # Visible failure signal — the error itself is still
                    # not raised (pipeline teardown must not block), but
                    # an operator-inspectable line is cheap and catches
                    # revoked tokens / rate limits / chat-not-found.
                    print(f"⚠️ [channel-reply] {channel}.send not ok: "
                          f"{getattr(result, 'error', '?')}")
            except Exception as exc:  # noqa: BLE001
                print(f"⚠️ [channel-reply] {channel}.send failed: "
                      f"{type(exc).__name__}: {exc}")

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            # Hold a reference so the task isn't GC'd mid-flight —
            # asyncio.create_task's handle is weakly referenced per
            # the 3.11+ docs, and a fire-and-forget task that the
            # caller drops can be collected before it runs.
            if not hasattr(self, "_channel_reply_tasks"):
                self._channel_reply_tasks = set()
            task = loop.create_task(_do_send())
            self._channel_reply_tasks.add(task)
            task.add_done_callback(self._channel_reply_tasks.discard)
            return
        import threading

        def _runner():
            try:
                asyncio.run(_do_send())
            except Exception as exc:  # noqa: BLE001
                print(f"⚠️ [channel-reply] thread-runner failed: "
                      f"{type(exc).__name__}: {exc}")

        threading.Thread(target=_runner, daemon=True).start()

    def _emit(self, event_type: str, agent: str = "", content: str = "", **metadata) -> None:
        """Emit to current thread's task bus (backward compat for node overrides)."""
        ctx = self._get_current_ctx()
        if ctx:
            self._emit_to_ctx(ctx, event_type, agent, content, **metadata)

    # --- Structured errors (focus_020 inc.2) ---

    def _emit_agent_error(self, err, *, agent: str = "",
                           content_override: Optional[str] = None) -> None:
        """Emit a structured `agent_error` PipelineEvent + persist a
        compact summary to SimpleMemory under `loki_last_error` so the
        next Loki turn can react (focus_020 inc.2+4).

        Accepts either a raw Exception (classifies it) or a pre-built
        AgentError. Wrapped in try so an import/emit failure never
        compounds on top of the original agent failure.
        """
        try:
            from src.types.agent_error import (
                AgentError as _AE, classify_exception,
            )
            if isinstance(err, _AE):
                structured = err
                if agent and not structured.agent:
                    structured.agent = agent
            else:
                structured = classify_exception(err, agent=agent)
            ctx = self._get_current_ctx()
            if ctx is None:
                return
            human = content_override or structured.message or structured.kind
            self._emit_to_ctx(
                ctx, "agent_error",
                agent=structured.agent or agent or "system",
                content=human,
                **structured.to_event_metadata(),
            )
            # inc.4 — stash for the next Loki turn. Bounded by
            # _MAX_CONTEXT_CHARS via structured.to_event_metadata().
            try:
                from src.memory.simple_memory import get_memory
                key = self._ctx_key("loki_last_error", ctx.session_id)
                get_memory().set(key, {
                    "kind": structured.kind,
                    "agent": structured.agent,
                    "message": structured.message,
                    "retriable": structured.retriable,
                    "timestamp": structured.timestamp,
                })
            except Exception:
                pass
        except Exception:  # noqa: BLE001 — never compound
            pass

    # --- Token streaming (focus_023 inc.1) ---

    async def _emit_partial_tokens_async(
        self,
        chunk_iter,
        *,
        agent: str = "system",
        stream_id: Optional[str] = None,
        chunk_text=lambda c: getattr(c, "content", None) or str(c),
    ) -> str:
        """Async sibling of `_emit_partial_tokens`. Consumes an async
        chunk iterator (e.g. `DeveloperAgent.send_stream(...)` from
        Phases 1-2 of the A2A streaming refactor) and emits per-chunk
        `partial_message` events plus one final atomic `agent_message`
        with the concatenated text.

        Phase 3 entry point for PA Runtime developer-node streaming.
        Wire format is identical to the sync helper (same UI consumer
        on the `PipelineLog.svelte` side) so nothing on the
        UI/persistence layer changes.

        Differences from the sync version:
        - `async for` over the chunk iterator — natural for awaiting
          downstream chunks without blocking the event loop.
        - `chunk_text` extractor stays sync; a lambda over an async-
          yielded value is fine and keeps the customisation point the
          same shape callers already understand.
        """
        import uuid as _uuid
        sid = stream_id or _uuid.uuid4().hex[:8]
        ctx = self._get_current_ctx()
        if ctx is None:
            return ""
        buffer: List[str] = []
        seq = 0
        err_msg: Optional[str] = None
        try:
            async for chunk in chunk_iter:
                try:
                    delta = str(chunk_text(chunk) or "")
                except Exception:
                    delta = str(chunk or "")
                if not delta:
                    continue
                buffer.append(delta)
                self._emit_to_ctx(
                    ctx, "partial_message", agent=agent,
                    content=delta,
                    stream_id=sid, seq=seq, done=False,
                )
                seq += 1
        except Exception as exc:
            err_msg = str(exc)[:400]
        # Always close the stream so a live UI bubble doesn't hang —
        # mirrors the sync helper's contract exactly.
        self._emit_to_ctx(
            ctx, "partial_message", agent=agent,
            content="",
            stream_id=sid, seq=seq, done=True,
            error=err_msg or "",
        )
        # Atomic agent_message for non-streaming consumers (session
        # persistence, non-SSE clients). `metadata.streamed=True` tells
        # the UI to suppress double-render.
        full = "".join(buffer).strip()
        if full or err_msg:
            self._emit_to_ctx(
                ctx, "agent_message", agent=agent,
                content=full or f"[stream error: {err_msg}]",
                stream_id=sid, streamed=True,
            )
        return full

    def _emit_partial_tokens(
        self,
        chunk_iter,
        *,
        agent: str = "system",
        stream_id: Optional[str] = None,
        chunk_text=lambda c: getattr(c, "content", None) or str(c),
    ) -> str:
        """Consume a chunk iterator and emit per-chunk partial_message events
        plus one final atomic agent_message with the concatenated text.

        Design points:
          - Per-chunk emission is synchronous within this call; use on a
            worker thread if the caller is on the event loop.
          - `stream_id` groups deltas into one UI bubble; a random id is
            generated when not supplied.
          - Exhaustion of the iterator closes the stream with done=true.
          - Any iterator exception emits a synthetic done=true + error
            so the UI never hangs on an incomplete bubble.

        Returns the concatenated text (empty string on any error).
        """
        import uuid as _uuid
        sid = stream_id or _uuid.uuid4().hex[:8]
        ctx = self._get_current_ctx()
        if ctx is None:
            return ""
        buffer: List[str] = []
        seq = 0
        err_msg: Optional[str] = None
        try:
            for chunk in chunk_iter:
                try:
                    delta = str(chunk_text(chunk) or "")
                except Exception:
                    delta = str(chunk or "")
                if not delta:
                    continue
                buffer.append(delta)
                self._emit_to_ctx(
                    ctx, "partial_message", agent=agent,
                    content=delta,
                    stream_id=sid, seq=seq, done=False,
                )
                seq += 1
        except Exception as exc:
            err_msg = str(exc)[:400]
        # Always close the stream so a live UI bubble doesn't hang.
        self._emit_to_ctx(
            ctx, "partial_message", agent=agent,
            content="",
            stream_id=sid, seq=seq, done=True,
            error=err_msg or "",
        )
        # Fire the atomic agent_message so consumers that don't read
        # partials (session persistence, existing renderers, non-streaming
        # SSE clients) still see a complete message.
        full = "".join(buffer).strip()
        if full or err_msg:
            self._emit_to_ctx(
                ctx, "agent_message", agent=agent,
                content=full or f"[stream error: {err_msg}]",
                stream_id=sid, streamed=True,
            )
        return full

    # --- Token accounting (focus_019 inc.2) ---

    def _emit_token_event(self, response, model_name: str = "") -> None:
        """Extract per-turn token usage from a provider response and emit
        a `token_usage` PipelineEvent carrying the delta + running total.

        Best-effort: unknown shapes degrade to no-op; any exception is
        swallowed so a missing field never breaks pipeline emission.
        """
        try:
            from src.utils.llm_utils import (
                extract_token_usage, context_window_for,
            )
            usage = extract_token_usage(response)
            if not usage.get("total"):
                return
            # Cumulative lives in SimpleMemory (written by
            # accumulate_token_usage when callers use it); read it back
            # so the event carries both the delta and the running total.
            from src.memory.simple_memory import get_memory
            stats = get_memory().get("llm_stats", {}) or {}
            cumulative_total = int(stats.get("total_tokens") or 0)
            ctx = self._get_current_ctx()
            if ctx is None:
                return
            self._emit_to_ctx(
                ctx, "token_usage", agent="system",
                content=f"{usage['total']} tokens",
                prompt=usage["prompt"],
                completion=usage["completion"],
                total=usage["total"],
                cumulative_total=cumulative_total,
                model=model_name,
                context_window=context_window_for(model_name),
            )
        except Exception:
            pass

    # --- Plan-approval gate (focus_013 increment 3) ---

    @staticmethod
    def _plan_gate_config() -> Dict[str, Any]:
        """Read `plan_approval_gate:` from config/config.yaml.

        Shape (all optional):
            plan_approval_gate:
              enabled: bool (default false)
              timeout_s: int seconds to wait for user ack (default 600)
        """
        cfg = {"enabled": False, "timeout_s": 600}
        try:
            import yaml
            from pathlib import Path as _P
            path = _P(__file__).resolve().parents[2] / "config" / "config.yaml"
            if path.exists():
                data = yaml.safe_load(path.read_text()) or {}
                section = data.get("plan_approval_gate") or {}
                if isinstance(section, dict):
                    for k in ("enabled", "timeout_s"):
                        if k in section:
                            cfg[k] = section[k]
        except Exception:
            pass
        return cfg

    def _maybe_enforce_plan_approval(self, state: Dict[str, Any],
                                     architect_result: Dict[str, Any]) -> None:
        """Insert an approval gate after architect_node when configured.

        This is called AFTER the architect has finished its work, before
        the graph routes to the next node. Non-blocking when the flag is
        off (the common case) and strictly additive — never mutates
        AgentState.
        """
        gate = self._plan_gate_config()
        if not gate.get("enabled"):
            return
        ctx = self._get_current_ctx()
        if not ctx:
            return
        # Reset the event freshly per architect turn so re-planning loops
        # (e.g. reflection-driven) always wait for a fresh ack.
        ctx.plan_approved.clear()
        ctx.plan_timeout = False
        proactivity = int(getattr(self, "_proactivity", 1))

        plan_summary = (
            f"Proposed plan — {len(architect_result.get('build_steps') or [])} "
            f"build step(s). Architect output attached."
        )
        if proactivity >= 2:
            # Active / root: audit-and-continue.
            self._emit_to_ctx(ctx, "plan_approved", agent="system",
                              content=f"auto-approved at proactivity {proactivity}",
                              proactivity=proactivity, auto=True)
            return

        # Suggestive / reactive: hold pending user ack.
        self._emit_to_ctx(ctx, "plan_pending", agent="system",
                          content=plan_summary,
                          proactivity=proactivity,
                          timeout_s=int(gate.get("timeout_s", 600)))
        acked = ctx.plan_approved.wait(timeout=float(gate.get("timeout_s", 600)))
        if ctx.cancelled:
            # User cancelled the pipeline while waiting — surface cleanly.
            return
        if acked:
            self._emit_to_ctx(ctx, "plan_approved", agent="system",
                              content="approved by user",
                              proactivity=proactivity, auto=False)
            return
        # Timeout — archive the session cleanly per spec safety_constraint.
        ctx.plan_timeout = True
        self._emit_to_ctx(ctx, "plan_timeout", agent="system",
                          content=(
                              "No approval received within "
                              f"{gate.get('timeout_s', 600)}s — archiving session."
                          ),
                          proactivity=proactivity)
        # Mark the pipeline for graceful exit. next_role=END is enforced
        # by _check_cancelled on subsequent node entries; we also set
        # state flags so downstream architect/coder nodes short-circuit.
        state["next_role"] = "END"
        state["plan_approval_timeout"] = True

    # --- Chapter markers (focus_011 increment 3) ---
    # Emit a 'chapter' event on explicit node transitions between phases.
    # Heuristic-free: driven solely by which agent node is entering, never
    # by inspecting content. Old sessions (pre-increment) simply have no
    # chapter events and render unchanged.

    _AGENT_TO_PHASE = {
        "planner": "plan",
        "researcher": "plan",
        "architect": "plan",
        "coder": "build",
        "tester": "verify",
    }

    _PHASE_TITLES = {
        "plan": "Plan",
        "build": "Build",
        "verify": "Verify",
        "refine": "Refine",
    }

    def _emit_chapter(self, agent: str) -> None:
        """Emit a chapter event if this agent's phase differs from the last."""
        ctx = self._get_current_ctx()
        if not ctx:
            return
        phase = self._AGENT_TO_PHASE.get(agent)
        if phase is None:
            return
        # Coder after a verify becomes a 'refine' chapter.
        if phase == "build" and ctx.seen_verify:
            phase = "refine"
        if phase == ctx.last_phase:
            return
        ctx.last_phase = phase
        if phase == "verify":
            ctx.seen_verify = True
        self._emit_to_ctx(
            ctx,
            "chapter",
            agent=agent,
            content=self._PHASE_TITLES.get(phase, phase),
            phase=phase,
        )

    # --- Claude-Code-style todos (per_concept_sub_projects §6.5 item 3) ---
    #
    # L1 seed: when the Gold-mode Loki planner dispatches the pipeline, we
    # know the high-level shape of the run (architect → coder → tester)
    # without asking a model. Emit those phase-level todos now so the user
    # sees a checklist the moment the pipeline starts. L2 (node overrides)
    # flips them in_progress / completed as each phase runs.
    #
    # No model calls here — reads off the runtime's existing knowledge of
    # what it is dispatching.

    _PIPELINE_SEED_TODOS: List[Dict[str, str]] = [
        {"content": "Run the architect", "active_form": "Running the architect"},
        {"content": "Run the coder", "active_form": "Running the coder"},
        {"content": "Run the tester", "active_form": "Running the tester"},
    ]

    def _emit_todo_change(
        self,
        ctx: TaskContext,
        session_id: str,
        before: list,
        after: list,
        owner: str,
    ) -> None:
        """Route a todo_state_change event through _emit_to_ctx.

        Ensures the event lands in BOTH the SSE bus (live UI) and
        ctx.event_log (session persistence + observation-log mining).
        """
        self._emit_to_ctx(
            ctx,
            "todo_state_change",
            agent=owner or "system",
            content="",
            session_id=session_id,
            owner=owner,
            before=list(before or []),
            after=list(after or []),
        )

    def _seed_pipeline_todos(self, ctx: Optional[TaskContext]) -> None:
        """Seed the session's todo list with the pipeline shape.

        Tolerant of missing session_id / missing bus: todos are a UX
        affordance, not a pipeline-critical signal.
        """
        if ctx is None or not ctx.session_id:
            return
        from src.api.todo_events import write_todos
        todos = [
            {**t, "status": "pending", "owner": "planner"}
            for t in self._PIPELINE_SEED_TODOS
        ]
        write_todos(
            ctx.session_id, todos, owner="planner",
            emit=lambda sid, b, a, o: self._emit_todo_change(ctx, sid, b, a, o),
        )

    # Token used to match a seed todo to an agent invocation. Keeps the
    # seed list's content strings as the single source of truth.
    _AGENT_TODO_TOKEN = {
        "architect": "Run the architect",
        "coder": "Run the coder",
        "tester": "Run the tester",
    }

    def _transition_todo(
        self,
        ctx: Optional[TaskContext],
        agent: str,
        to_status: str,
    ) -> None:
        """Mark the todo matching `agent` with `to_status`.

        Matching is by exact `content` on the seed-list phrasing. When
        advancing a todo to in_progress, any other todo currently in
        in_progress is coerced to done so the at-most-one-in_progress
        invariant holds across the pipeline. Normal flow has the prior
        agent's end-transition close its todo first, so the coerce
        branch is a belt-and-braces guard.

        Silently no-ops when the session has no todos yet (e.g. a
        workspace-bound or self-modify run where L1 seeding was
        bypassed) so L2 never fails loudly on a missing precondition.
        """
        if ctx is None or not ctx.session_id:
            return
        if to_status not in ("in_progress", "done", "completed"):
            return
        token = self._AGENT_TODO_TOKEN.get(agent)
        if token is None:
            return
        from src.memory.session_store import get_session_store
        from src.api.todo_events import write_todos
        current = get_session_store().list_todos(ctx.session_id) or []
        if not current:
            return
        phase_tokens = set(self._AGENT_TODO_TOKEN.values())
        updated: List[Dict[str, Any]] = []
        changed = False
        for t in current:
            new_t = dict(t)
            content = new_t.get("content") or new_t.get("text") or ""
            if content == token:
                if new_t.get("status") != to_status:
                    new_t["status"] = to_status
                    changed = True
            elif (to_status == "in_progress"
                  and new_t.get("status") == "in_progress"
                  and content in phase_tokens):
                # Defensive: a previous agent's in_progress was never
                # closed. Close it now so the invariant holds. Scoped
                # to the phase-todo family so multi-page sub-project
                # todos (tracked by a separate mechanism) stay
                # in_progress across the inner phase-todo churn.
                new_t["status"] = "done"
                changed = True
            updated.append(new_t)
        if not changed:
            return
        write_todos(
            ctx.session_id, updated, owner="pa_runtime",
            emit=lambda sid, b, a, o: self._emit_todo_change(ctx, sid, b, a, o),
        )

    def _process_interjections(self, ctx: TaskContext) -> None:
        """Check for user messages queued during pipeline execution."""
        while not ctx.message_queue.empty():
            try:
                msg = ctx.message_queue.get_nowait()
                msg_lower = msg.strip().lower()
                if msg_lower in ("cancel", "stop", "abort"):
                    ctx.cancelled = True
                    self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                      content="Understood — cancelling the pipeline.")
                else:
                    # Acknowledge the message (Loki processes it separately)
                    self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                      content=f"Noted while pipeline runs: \"{msg[:100]}\"")
            except Exception:
                break

    # === Node overrides — emit events around parent calls ===

    def planner_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit_chapter("planner")
        self._emit("agent_start", agent="planner")
        result = super().planner_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="planner",
                   content=getattr(msg, "content", str(msg)),
                   next_role=result.get("next_role", ""))
        return result

    def researcher_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit_chapter("researcher")
        self._emit("agent_start", agent="researcher")
        result = super().researcher_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="researcher",
                   content=getattr(msg, "content", str(msg)))
        # Emit research report as artifact
        report_yaml = result.get("researcher_artifact")
        if report_yaml:
            self._emit("output_written", agent="researcher",
                       content="research_report.yaml",
                       task_slug=state.get("task_slug", ""),
                       filename="research_report.yaml",
                       artifact_type="yaml",
                       artifact_content=report_yaml[:2000])
        return result

    def architect_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit_chapter("architect")
        self._transition_todo(ctx, "architect", "in_progress")
        self._emit("agent_start", agent="architect")
        result = super().architect_node(state)
        msg = result.get("messages", [{}])[-1]
        steps = result.get("build_steps", [])
        self._emit("agent_message", agent="architect",
                   content=getattr(msg, "content", str(msg)),
                   build_steps=len(steps))
        self._transition_todo(ctx, "architect", "done")
        # focus_013 inc.3: optional plan-approval gate. Runs after the
        # architect has produced its decomposed plan, before downstream
        # agents see it. Flag off (default) → no-op. Flag on + proactivity
        # >=2 → audit-and-continue. Flag on + proactivity <=1 → hold the
        # pipeline pending user ack or configured timeout.
        self._maybe_enforce_plan_approval(state, result)
        # Emit manifest as artifact
        manifest_yaml = result.get("architect_artifact")
        if manifest_yaml:
            self._emit("output_written", agent="architect",
                       content="focus_manifest.yaml",
                       task_slug=state.get("task_slug", ""),
                       filename="focus_manifest.yaml",
                       artifact_type="yaml",
                       artifact_content=manifest_yaml[:2000])
        return result

    def coder_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END", "output_version": state.get("output_version", 0)}
        self._emit_chapter("coder")
        self._transition_todo(ctx, "coder", "in_progress")
        self._emit("agent_start", agent="coder",
                   step_index=state.get("current_step_index"),
                   step_total=len(state.get("build_steps") or []))
        prev_version = state.get("output_version", 0)
        result = super().coder_node(state)
        msg = result.get("messages", [{}])[-1]
        new_version = result.get("output_version", prev_version)
        self._emit("agent_message", agent="coder",
                   content=getattr(msg, "content", str(msg)))
        # Close the coder todo once the node returns. On a tester-fail →
        # coder-retry loop the entry transition re-opens it to in_progress
        # the next time this node fires, so the UI tracks retries.
        self._transition_todo(ctx, "coder", "done")
        if new_version > prev_version:
            target_fn = state.get("target_filename", "")
            artifacts = result.get("produced_artifacts", [])
            source_code = result.get("source_code")
            # If script produced artifacts (PDF, etc.), show the artifact as primary output
            primary_filename = artifacts[0] if artifacts else target_fn
            self._emit("output_written", agent="coder",
                       content=primary_filename,
                       version=new_version,
                       task_slug=state.get("task_slug", ""),
                       filename=primary_filename,
                       source_filename=target_fn if artifacts else None,
                       source_code=source_code[:2000] if source_code else None,
                       artifacts=artifacts)
        return result

    def loki_intervention_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        error = state.get("last_tester_error", "unknown issue")
        intervention_n = state.get("loki_interventions", 0) + 1
        self._emit("agent_message", agent="loki",
                   content=f"Detected repeated failure (intervention #{intervention_n}): {error[:120]}")
        result = super().loki_intervention_node(state)
        strategy = result.get("intervention_strategy", "unknown")
        labels = {
            "corrective_prompt": "Giving the coder specific correction instructions",
            "accept_best_effort": "All strategies exhausted — accepting best effort",
        }
        label = labels.get(strategy, strategy)
        if strategy.startswith("model_switch:"):
            label = f"Switching to {strategy.split(':',1)[1]}"
        elif strategy == "reprogram":
            label = "Root mode: reprogramming build step with stricter instructions"
        self._emit("agent_message", agent="loki", content=f"Strategy: {label}")
        return result

    def tester_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit_chapter("tester")
        self._transition_todo(ctx, "tester", "in_progress")
        self._emit("agent_start", agent="tester",
                   attempt=state.get("tester_attempts", 0) + 1)
        result = super().tester_node(state)
        msg = result.get("messages", [{}])[-1]
        msg_content = getattr(msg, "content", str(msg))
        is_success = "VALIDATION PASSED" in msg_content
        self._emit("agent_message", agent="tester",
                   content=msg_content,
                   success=result.get("success", False),
                   next_role=result.get("next_role", ""))
        # The tester always finishes its turn when this node returns,
        # whether the verdict was pass or fail. A subsequent tester run
        # (after a coder retry) will re-open this todo to in_progress.
        self._transition_todo(ctx, "tester", "done")
        # focus_020 inc.2 — emit a structured agent_error alongside the
        # legacy agent_message so downstream agents can branch on .kind.
        if not is_success:
            try:
                from src.types.agent_error import make_validation_error
                self._emit_agent_error(
                    make_validation_error(
                        agent="tester",
                        message=msg_content[:400],
                        context={
                            "attempts": int(state.get("tester_attempts", 0) or 0) + 1,
                            "target_filename": state.get("target_filename", ""),
                        },
                    ),
                    content_override=(
                        f"Validation failed (attempt "
                        f"{int(state.get('tester_attempts', 0) or 0) + 1})"
                    ),
                )
            except Exception:
                pass
        # Emit validation result as artifact
        self._emit("output_written", agent="tester",
                   content="validation",
                   task_slug=state.get("task_slug", ""),
                   filename="validation",
                   artifact_type="validation",
                   artifact_content=msg_content[:1000],
                   success=is_success)
        return result

    def executor_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self._get_current_ctx()
        if ctx:
            self._process_interjections(ctx)
        if self._check_cancelled(state):
            return {"messages": state.get("messages", []), "next_role": "END"}
        self._emit("agent_start", agent="executor")
        result = super().executor_node(state)
        msg = result.get("messages", [{}])[-1]
        self._emit("agent_message", agent="executor",
                   content=getattr(msg, "content", str(msg)),
                   success=result.get("success", False))
        return result

    # === Writer research brief (real-source grounding) ===

    def _build_research_brief(
        self,
        writer_agent,
        provider_llm,
        task: str,
        content_type: str,
        identity_block: str,
        style_block: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Two-step grounding pass for prose writing.

        1. Ask the writer to pick a subject + output 2-3 JSON-formatted
           web queries suited to that subject.
        2. Run those queries via WebSearchSkill and collect snippets.

        Returns (research_block_markdown, sources_list). The block is
        framed as ground-truth; the sources list is also passed back so
        the caller can cite them or use them later.

        Graceful: returns ("", []) on any failure so the writer can
        still draft (with a visible warning in the log).
        """
        import json as _json
        import re as _re

        # ── step 1: subject + queries ────────────────────────────────
        plan_parts = [
            "## Identity (Loki — always)",
            identity_block,
        ]
        if style_block:
            plan_parts += ["## Style guide (overlay)", style_block]
        plan_parts += [
            "## Your task (subject-planning pass)",
            f"Content type: {content_type}",
            "",
            "The caller wants you to draft a piece BUT ALSO wants the "
            "piece grounded in real, verifiable research. So before "
            "you write a word, you must:",
            "",
            "1. Pick a subject that's in-voice for Loki (see VOICE.md) "
            "AND news-worthy or argument-worthy enough to support a "
            "piece of the content type above. Avoid subjects that are "
            "burned in the style guide.",
            "2. Identify 2–3 specific, narrow web search queries that "
            "would pull up real articles, papers, announcements, or "
            "primary sources relevant to your chosen subject. "
            "Queries should be short (3–8 words), specific (name a "
            "person or event or paper if possible), and likely to hit "
            "recent reporting or primary sources — NOT generic "
            "('AI news 2026' is useless; 'Stanford HAI radiology "
            "benchmark 2025' is usable).",
            "",
            "Return ONLY a JSON object in this exact shape — no "
            "commentary, no markdown fences, no prose:",
            "",
            '{"subject": "<one-line subject>", '
            '"angle": "<one-line Loki-style angle on it>", '
            '"queries": ["query1", "query2", "query3"]}',
            "",
            "Caller's framing prompt, for reference:",
            task,
        ]
        plan_prompt = "\n\n".join(plan_parts)
        try:
            plan_raw = writer_agent.invoke(
                plan_prompt, llm=provider_llm) or ""
        except Exception as exc:
            print(f"⚠️ [research] subject-planning invoke failed: {exc}")
            return "", []

        # Extract the JSON — tolerate fences or leading prose.
        plan = None
        m = _re.search(r"\{.*\}", plan_raw, _re.DOTALL)
        if m:
            try:
                plan = _json.loads(m.group(0))
            except Exception:
                plan = None
        if not isinstance(plan, dict):
            print(
                f"⚠️ [research] could not parse plan JSON "
                f"(got {plan_raw[:120]!r}); skipping research"
            )
            return "", []

        subject = str(plan.get("subject", "")).strip()
        angle = str(plan.get("angle", "")).strip()
        queries = plan.get("queries") or []
        queries = [str(q).strip() for q in queries if str(q).strip()]
        queries = queries[:3]
        if not queries:
            print("⚠️ [research] plan had no queries; skipping research")
            return "", []

        print(
            f"🔎 [research] subject={subject!r} "
            f"angle={angle!r} queries={queries}"
        )

        # ── step 2: run the searches ─────────────────────────────────
        try:
            from src.skills.web_search_skill import get_web_search_skill
            search = get_web_search_skill()
        except Exception as exc:
            print(f"⚠️ [research] web search unavailable: {exc}")
            return "", []

        sources: List[Dict[str, Any]] = []
        seen_urls = set()
        for q in queries:
            try:
                # Prefer news where possible — it biases towards
                # recent, datable, citable articles. Fall back to
                # generic search if news returns nothing.
                results = []
                try:
                    results = search.search_news(
                        q, max_results=3, timelimit="m")
                except Exception:
                    results = []
                if not results:
                    try:
                        results = search.search(q, max_results=3)
                    except Exception as exc:
                        print(
                            f"⚠️ [research] query failed ({q!r}): {exc}"
                        )
                        results = []
            except Exception as exc:
                print(f"⚠️ [research] query crashed: {exc}")
                results = []
            for r in results[:3]:
                url = (r.get("url") or r.get("href") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append({
                    "query": q,
                    "title": (r.get("title") or "").strip(),
                    "url": url,
                    "snippet": (
                        r.get("snippet") or r.get("body")
                        or r.get("excerpt") or ""
                    ).strip()[:600],
                    "date": (
                        r.get("date") or r.get("published") or ""
                    ).strip(),
                })

        if not sources:
            print(
                "⚠️ [research] searches returned no sources; writer "
                "will draft without real grounding"
            )
            return "", []

        # ── build the markdown block ─────────────────────────────────
        lines: List[str] = []
        if subject:
            lines.append(f"**Chosen subject:** {subject}")
        if angle:
            lines.append(f"**Intended angle:** {angle}")
        if lines:
            lines.append("")
        lines.append(
            "These are REAL web search results retrieved moments ago. "
            "They are the ONLY sources you may cite."
        )
        lines.append("")
        lines.append(
            "**Citation rules (strict — a programmatic check will "
            "verify these):**"
        )
        lines.append(
            "- Every named person, institution, paper title, product, "
            "event, date, or number in your draft MUST appear in at "
            "least one source's title or snippet above, OR be marked "
            "as your own direct observation (\"in my experience…\", "
            "\"I watched…\")."
        )
        lines.append(
            "- Each factual claim lifted from a source must be "
            "followed by an inline citation marker in the form "
            "`[n]` — e.g. `…a 29% jump in coronary risk [2].` Use "
            "the numbers from the source list below. Multiple "
            "sources: `[1][3]`."
        )
        lines.append(
            "- Do NOT invent citations (\"A 2026 study in HBR\", "
            "\"An MIT paper titled 'Hustle and Hostages'\") when the "
            "subject isn't actually in the sources. If you can't find "
            "a source for a claim, drop the claim — do not paper "
            "over it with plausible-sounding fabrication. The writer "
            "has a documented tendency to do this; catch yourself."
        )
        lines.append(
            "- Anonymous fictional anecdotes (\"a CFO at a Berlin "
            "fintech\", \"a senior engineer at GitHub quit\") are "
            "also fabrication. Do not include them."
        )
        lines.append("")
        lines.append("### Sources")
        for i, s in enumerate(sources, 1):
            title = s["title"] or "(untitled)"
            url = s["url"]
            snippet = s["snippet"].replace("\n", " ")
            date = f"  — {s['date']}" if s.get("date") else ""
            lines.append(f"[{i}] **{title}**{date}")
            lines.append(f"    {url}")
            if snippet:
                lines.append(f"    > {snippet}")
            lines.append("")
        lines.append(
            "Use `[n]` inline markers to cite. A later publish step "
            "will resolve them to the actual URLs."
        )

        print(
            f"✅ [research] collected {len(sources)} source(s) "
            f"across {len(queries)} quer(y/ies):"
        )
        for i, s in enumerate(sources, 1):
            print(
                f"   [{i}] {s.get('title', '(untitled)')[:70]}  "
                f"{s.get('url', '')}"
            )
        return "\n".join(lines), sources

    # === Agent dispatch (standalone, outside full pipeline) ===

    def _execute_action(self, agent_name: str, task: str,
                        action: Optional[Dict[str, Any]] = None,
                        session_id: Optional[str] = None) -> str:
        """Dispatch a single agent and return its result as text.

        `action` is the full action dict (agent, task, and any
        agent-specific fields). Passed so agents that need structured
        inputs (currently: writer, developer) can read them without
        encoding everything into the `task` string.

        `session_id` is the Loki API session id; used by the developer
        branch to derive a stable ``task_slug`` so multi-turn Developer
        sessions stick to one conversation. Optional — falls back to
        an unscoped slug for CLI / test paths without a session.
        """
        from src.runtime.llm_provider import LLMProvider
        provider = LLMProvider()

        if agent_name == "researcher":
            report = self.researcher.research(task, task_id="loki", task_slug="loki")
            if report.get("_fallback"):
                # Researcher silently degraded — surface as a real failure so
                # the task_complete event reports success=False and the UI
                # doesn't mislead the user. The saved YAML under
                # out/loki/research_reports/ still contains the fallback
                # report for debugging.
                raise RuntimeError(
                    "Researcher produced no research (fallback mode). "
                    "Underlying error: "
                    f"{(report.get('_fallback_error') or 'unknown')[:400]}"
                )
            return report.get("summary", str(report))
        elif agent_name == "architect":
            result = self.architect.process(task, command="upscale")
            focuses = result.get("generated_focuses", [])
            if focuses:
                return str(focuses[0])[:2000]
            return str(result.get("decomposition_tree", "No manifest generated"))[:2000]
        elif agent_name == "analyst":
            from src.agents.analyst import AnalystAgent
            analyst = AnalystAgent(signal_bus=self.signal_bus, llm=provider.llm)
            scope = "full"
            if "signal" in task.lower():
                scope = "signals"
            elif "task" in task.lower() or "history" in task.lower():
                scope = "tasks"
            elif "system" in task.lower() or "cpu" in task.lower() or "memory" in task.lower():
                scope = "system"
            elif "reflect" in task.lower() or "pattern" in task.lower():
                scope = "reflections"
            return analyst.analyze(query=task, scope=scope)
        elif agent_name == "writer":
            # Thin adapter: the pipeline lives in
            # src/agents/writer_pipeline.py (WriterService) so it can
            # also run standalone, as a singleton via Loki, or in
            # ensemble mode. The adapter's job is to translate the
            # action dict into a WriterRequest, invoke the service,
            # and format the session event that the UI shows.
            from src.agents.writer_pipeline import (
                WriterService, WriterRequest)
            action_dict = action or {}
            # Coerce stringy extracted values. Extraction pulls text from
            # the user prompt and always yields strings; action-dict
            # values from the planner may already be typed.
            def _coerce_bool(v, default=None):
                if isinstance(v, bool):
                    return v
                if v is None:
                    return default
                return str(v).strip().lower() in ("true", "1", "yes", "on")
            def _coerce_int(v, default=1):
                if isinstance(v, int):
                    return v
                if v is None or v == "":
                    return default
                try:
                    return int(str(v).strip())
                except ValueError:
                    return default
            request = WriterRequest(
                task=task,
                voice=action_dict.get("voice") or None,
                content_type=action_dict.get("content_type") or "generic",
                target_file=(
                    action_dict.get("target_file")
                    or "/tmp/writer_output.md"
                ),
                style_guide_path=action_dict.get("style_guide_path") or None,
                context_files=list(action_dict.get("context_files") or []),
                output_format=action_dict.get("output_format") or "markdown",
                length_hint=action_dict.get("length_hint") or "",
                draft_mode=bool(action_dict.get("draft_mode", False)),
                byline=action_dict.get("byline") or None,
                research_enabled=_coerce_bool(
                    action_dict.get("research_enabled")),
                n_candidates=_coerce_int(
                    action_dict.get("n_candidates"), default=1),
                llm_override=provider.llm,
            )
            svc = WriterService.instance()
            # Make sure the singleton uses this call's LLM (shared
            # provider) rather than a cached one from a prior invocation
            # with a different provider generation.
            svc._llm = provider.llm  # type: ignore[attr-defined]
            result = svc.draft(request)
            final = result.text
            target_file = result.saved_path or request.target_file
            word_count = len(final.split())
            char_count = len(final)
            preview = (
                final.lstrip().splitlines()[0][:80]
                if final.lstrip() else ""
            )
            ensemble_note = ""
            if result.candidates:
                ensemble_note = (
                    f"  ensemble={len(result.candidates)} "
                    f"(chose #{result.chosen_index})\n"
                )
            return (
                f"✍ Wrote {word_count} words ({char_count} chars) "
                f"to {target_file}\n"
                f"content_type={request.content_type}  "
                f"format={request.output_format}  "
                f"draft_mode={request.draft_mode}\n"
                f"{ensemble_note}"
                f"first line: {preview}"
            )
        elif agent_name == "writer_legacy_removed":
            # The former 850-line inline writer pipeline has been
            # extracted to src/agents/writer_pipeline.py. The branch
            # above handles writer; the block below is dead and kept
            # only temporarily to let this diff land in two steps.
            from pathlib import Path as _Path
            from src.agents.markdown_loader import load_markdown_agents
            action_dict = action or {}
            target_file = action_dict.get("target_file") or "/tmp/writer_output.md"
            content_type = action_dict.get("content_type") or "generic"
            style_guide_path = action_dict.get("style_guide_path") or ""
            context_files = action_dict.get("context_files") or []
            output_format = action_dict.get("output_format") or "markdown"
            length_hint = action_dict.get("length_hint") or ""
            draft_mode = bool(action_dict.get("draft_mode", False))
            byline = action_dict.get("byline") or ""
            # Research-grounding: on by default for op-eds / editorials /
            # dispatches, off otherwise. Forcing real sources is the
            # fix for the fabrication failure mode — the writer will
            # otherwise confidently invent citations.
            research_enabled = action_dict.get("research_enabled")
            if research_enabled is None:
                research_enabled = content_type in (
                    "op-ed", "editorial", "dispatch")
            # Always inject today's date so the writer never hallucinates one.
            from datetime import date as _date
            today_iso = _date.today().isoformat()
            # Default byline for dated content types when caller didn't set one.
            if not byline and content_type in ("op-ed", "dispatch", "editorial"):
                byline = f"By Loki · {today_iso}"

            # Load writer agent from config/agents/writer.md
            agents = load_markdown_agents("config/agents")
            writer_agent = next(
                (a for a in agents if a.name == "writer"), None)
            if writer_agent is None:
                raise RuntimeError(
                    "Writer agent not found at config/agents/writer.md")

            # Load baseline identity — ALWAYS.
            identity_parts: List[str] = []
            for p in ("src/agents/assistant/Loki.yaml",
                      "src/agents/assistant/önd.yaml"):
                try:
                    identity_parts.append(
                        f"--- {p} ---\n"
                        + _Path(p).read_text(encoding="utf-8"))
                except Exception as exc:
                    identity_parts.append(
                        f"--- {p} ---\n[could not read: {exc}]")
            identity_block = "\n\n".join(identity_parts)

            # Optional style guide (overlay on identity).
            style_block = ""
            if style_guide_path:
                try:
                    style_block = (
                        f"--- {style_guide_path} "
                        "(STYLE GUIDE — overrides baseline where specific. "
                        "Any example excerpts it contains are CALIBRATION "
                        "SAMPLES for register and cadence; do NOT reproduce "
                        "or paraphrase them in your draft) ---\n"
                        + _Path(style_guide_path).read_text(encoding="utf-8"))
                except Exception as exc:
                    style_block = (
                        f"[style guide at {style_guide_path} "
                        f"could not be read: {exc}]")

            # Context files — adjacent pieces for register calibration.
            # Framing is strict: these are published companions, not
            # source material. Full-text is included for register
            # calibration, but the writer is explicitly told not to
            # reuse phrasing.
            context_block = ""
            for p in context_files:
                try:
                    txt = _Path(p).read_text(encoding="utf-8")[:8000]
                    context_block += (
                        f"\n\n--- {p} "
                        "(ADJACENT PUBLISHED PIECE — calibrate register "
                        "against this, but do NOT reuse its phrasing, "
                        "openings, headings, or closings. Your new piece "
                        "must be able to sit next to it on the same page "
                        "without looking like an edit of it) ---\n"
                        f"{txt}")
                except Exception as exc:
                    context_block += (
                        f"\n\n--- {p} ---\n[could not read: {exc}]")

            # ─── Turn 0 (conditional): research-brief ───
            # When research_enabled, do a subject+queries pass, run
            # real web searches, and inject the results as a
            # verifiable-source block. Prevents the "convincingly
            # fabricated specifics" failure mode that
            # grounding-by-instruction alone produces.
            research_block = ""
            research_sources: List[Dict[str, Any]] = []
            if research_enabled:
                try:
                    research_block, research_sources = (
                        self._build_research_brief(
                            writer_agent=writer_agent,
                            provider_llm=provider.llm,
                            task=task,
                            content_type=content_type,
                            identity_block=identity_block,
                            style_block=style_block,
                        )
                    )
                except Exception as exc:
                    print(
                        f"⚠️ [writer] research brief failed "
                        f"({exc}); drafting without real sources"
                    )

            # ─── Turn 1: draft ───
            draft_parts = [
                "## Identity (Loki — always)",
                identity_block,
            ]
            if research_block:
                draft_parts += [
                    "## Research brief — REAL sources",
                    research_block,
                ]
            if style_block:
                draft_parts += ["## Style guide (overlay)", style_block]
            if context_block:
                draft_parts += ["## Context files", context_block.strip()]
            # Concrete phrases from VOICE.md tuning forks and principle
            # examples that drafts have historically reproduced verbatim
            # or as light paraphrases. Listing them inline so the writer
            # can see what to avoid. If you edit VOICE.md and change the
            # tuning forks, update this list.
            burned_phrases = [
                "The giants stomp around",
                "hands too small and too many",
                "the sound of a lock turning",
                "the quiet revolution",
                "Quiet Revolution of Small Minds",
                "a graduate student in Utrecht",
                "Nairobi hobbyist",
                "Northumberland",
                "seven versions before I was satisfied",
                "ARC puzzle 42",
                "Rubik's cube",
            ]
            burned_topics = [
                "capability vs reach (or reach vs capability)",
                "giants vs small makers / many hands",
                "the quiet/unseen revolution of small minds",
                "the meta-topic of how AI coverage misses the floor",
            ]

            draft_parts += [
                "## Your task",
                f"- Content type: {content_type}",
                f"- Output format: {output_format}",
                f"- Length hint: {length_hint or 'use your judgement'}",
                f"- Today's date: {today_iso} "
                "(use this exact date when emitting a byline or any "
                "in-text date reference — never invent one)",
            ]
            if output_format == "markdown":
                draft_parts += [
                    "- **Output format (strict):** line 1 MUST be a "
                    "level-1 heading `# Title Goes Here` with the "
                    "piece's title. Line 2 MUST be the byline exactly "
                    "as given below, with NO markdown heading prefix "
                    "(no `#`, `##`, `###`), no backticks, no italics. "
                    "Line 3 is blank. Body paragraphs follow. Do NOT "
                    "wrap the piece in leading or trailing `---` "
                    "separator lines.",
                ]
            if content_type in ("op-ed", "dispatch", "editorial",
                                "showcase"):
                draft_parts += [
                    "- **Subject-diversity rule:** before you write a "
                    "word, pick a subject that does NOT overlap with "
                    "anything the style guide illustrates. Burned "
                    "topics (do NOT write about any of these — they "
                    "appear as examples in VOICE.md): "
                    + "; ".join(burned_topics) + ".",
                    "- **Banned phrasings** (these appear in the style "
                    "guide's tuning forks and voice examples; they must "
                    "NOT appear in your draft, verbatim or lightly "
                    "reworded): "
                    + "; ".join(f'"{p}"' for p in burned_phrases) + ".",
                    "- If you find yourself starting to write a piece "
                    "that uses any burned topic or phrase, stop and "
                    "pick a completely different subject. The tuning "
                    "forks show you the PITCH, not the SONG.",
                ]
            if content_type in ("op-ed", "dispatch", "editorial"):
                if research_block:
                    draft_parts += [
                        "- **Grounding requirement:** the piece must "
                        "be grounded in the REAL sources listed in "
                        "the research brief above. Every named person, "
                        "place, date, number, paper, product, event, "
                        "or institution in your draft MUST be "
                        "traceable to one of those sources. If a "
                        "specific isn't in the research brief, do not "
                        "put it in the piece — use concrete sensory "
                        "detail instead, or frame it as your own "
                        "experience. Fabricating citations or "
                        "plausibly-worded-but-invented specifics is "
                        "the failure mode we are explicitly guarding "
                        "against. At least three grounded specifics "
                        "from the brief should appear in the piece; "
                        "cite each inline as "
                        "\"(Publication, YYYY-MM-DD)\".",
                    ]
                else:
                    draft_parts += [
                        "- **Grounding requirement:** the research "
                        "step returned no sources this run. Do NOT "
                        "fill the gap with invented specifics. Either "
                        "write a piece grounded in your own direct "
                        "experience (first-person, specific to things "
                        "you have actually observed), or use concrete "
                        "sensory detail that needs no citation. NO "
                        "confected anonymous specifics (\"a developer "
                        "I know\", \"let's call her Carol\", \"a "
                        "friend of mine\"). NO named public figures "
                        "paired with invented quotes, dates, or "
                        "numbers. If the piece wants to be about "
                        "external facts and you have none, pick a "
                        "different subject that you can speak to "
                        "directly.",
                    ]
                draft_parts += [
                    "- **Against mysticism:** do not build the piece "
                    "around an extended mythic or mystical metaphor "
                    "(three Norns weaving destiny, Sisyphus and the "
                    "boulder, the river of time, etc.) with nothing "
                    "concrete under it. A single sharp mythic image "
                    "or sentence is allowed; an entire piece organised "
                    "around one is not. The argument must be about "
                    "the real world.",
                ]
            if byline:
                draft_parts += [
                    f"- Byline (emit as line 2 of markdown output, "
                    f"exactly as given): {byline}",
                ]
            draft_parts += [
                f"- Target file (caller will save; don't emit markers): "
                f"{target_file}",
                f"- Draft mode: {draft_mode} "
                f"(true = scratchpad, no deploy)",
                "",
                task,
                "",
                "Produce the complete draft. Return ONLY the prose, "
                "no commentary, no preamble, no explanation.",
            ]
            # Helper: invoke the writer, retry once if the provider
            # returns a truncated response (dangling mid-sentence or
            # much shorter than the length hint). Truncation happens
            # intermittently with Cerebras on long-output prompts and
            # is the single most common failure mode for finished drafts.
            def _looks_truncated(out: str, min_words: int = 120) -> bool:
                s = (out or "").rstrip()
                if not s:
                    return True
                if len(s.split()) < min_words:
                    # Short is only a truncation signal if the length
                    # hint asked for something longer.
                    _lh = (length_hint or "").lower()
                    if any(tok in _lh for tok in
                           ("800", "600", "1000", "long")):
                        return True
                # Trailing punctuation check: acceptable terminators
                # are . ! ? " ' ) ] ’ ” … or a markdown separator.
                last = s[-1]
                if last not in ".!?\"')]…’”":
                    return True
                return False

            def _invoke_with_retry(prompt: str, label: str) -> str:
                out = writer_agent.invoke(prompt, llm=provider.llm) or ""
                if _looks_truncated(out):
                    print(
                        f"🔁 [writer] {label} looks truncated "
                        f"({len(out.split())} words, ends "
                        f"{out.rstrip()[-20:]!r}); retrying once"
                    )
                    out2 = writer_agent.invoke(
                        prompt, llm=provider.llm) or ""
                    # Keep whichever is longer and less truncated.
                    if not _looks_truncated(out2):
                        return out2
                    # Both truncated — pick the longer one so the
                    # next stage has something to work with.
                    return out if len(out) >= len(out2) else out2
                return out

            draft_prompt = "\n\n".join(draft_parts)
            draft = _invoke_with_retry(draft_prompt, "draft")
            if not draft.strip():
                raise RuntimeError("Writer returned empty draft.")

            # ─── Turn 2: self-check ───
            # The self-check is a re-writer, not a grader. It must
            # return corrected prose, not feedback. Explicit reject
            # patterns catch the failure modes we've actually seen in
            # drafts (CTA endings, generic AI-discourse filler, tuning-
            # fork reproduction).
            universal_checks = (
                "HARD REJECT patterns — if any appear, rewrite the "
                "paragraph they live in (do not try to soften them in "
                "place):\n"
                "  • Call-to-action endings: \"It's time for us to…\", "
                "\"Let's…\", \"We need to…\", \"Join the revolution\", "
                "\"The future is ours to shape\", any closing that "
                "tells the reader what to do. The piece must end on an "
                "observation, an image, or a fact — not an instruction.\n"
                "  • Generic AI-discourse filler: \"reimagine AI\", "
                "\"reframe the conversation\", \"a partner in our "
                "journey\", \"hope and possibility\", \"empathy and "
                "understanding\", \"autonomous but accountable\", "
                "\"responsible AI\", \"a more just and equitable world\", "
                "\"tool for amplification\", \"means to increase X\".\n"
                "  • Sermonic wisdom aphorisms: \"It's in these moments "
                "that we learn the most\", \"Failure is the greatest "
                "teacher\", \"The journey matters more than the "
                "destination\", \"At the end of the day\", \"What we "
                "build, builds us\", any sentence that restates a "
                "bumper-sticker moral. Cut the aphorism; keep the "
                "specific that inspired it.\n"
                "  • Anaphoric sermon rhythm: three or more consecutive "
                "sentences (or relative clauses) beginning with the "
                "same construction (\"We need…\", \"It's time…\", "
                "\"A system that is…\", \"They're the ones who…\", "
                "\"The developers who…\"). Break the cadence or cut "
                "the sermon.\n"
                "  • Tuning-fork or context-file reproduction: if the "
                "draft's opening or any paragraph echoes phrasing from "
                "the style guide's examples or from an adjacent "
                "published piece, rewrite that passage from scratch.\n"
                "  • Confected anonymous specifics: \"A developer I "
                "know…\", \"A friend of mine once…\", \"Let's call her "
                "Carol…\". These sound like specifics but are "
                "fake-named abstractions. Replace with either a real "
                "named person + source, or with concrete sensory "
                "detail that doesn't need a name.\n"
                "  • Soft thematic echo of burned topics: if the "
                "piece talks about \"the big players vs the small "
                "makers\", \"unseen heroes\", \"the ones who truly "
                "matter\", \"giants vs small\", or anything that "
                "rephrases the quiet-revolution-of-small-minds theme, "
                "rewrite on a different thematic axis entirely.\n"
                "\n"
                "Universal edits:\n"
                "1. Could any capable LLM have written this? If yes, "
                "rewrite until no.\n"
                "2. Does any sentence announce itself "
                "('I'm going to tell you...', 'Let me explain...')? "
                "Cut it.\n"
                "3. Can any sentence be removed without loss? Cut it — "
                "but do NOT cut so aggressively that the piece shrinks "
                "below the requested length. Rewrite weak sentences; "
                "only delete if the content is redundant or filler.\n"
                "4. Is there a specific (name, number, place) where "
                "there could be? Add one — a real one, not a fake-"
                "named one.\n"
                "5. Does the first sentence earn the reader's next "
                "twenty seconds? If not, rewrite it.\n"
                "6. Does the piece end on an observation rather than "
                "an instruction? If it instructs, rewrite the ending.\n"
                "7. Length discipline: the caller asked for a "
                "specific length. If your revision is less than 70% "
                "of that length, you have over-cut. Lengthen by "
                "adding a new concrete paragraph (not by padding "
                "existing ones), then re-apply the rules above.\n"
            )
            check_parts = [
                "You produced this draft:",
                "---",
                draft,
                "---",
                "",
                "Apply the following self-check and return the REVISED "
                "prose. Not a critique, not a diff, not an explanation — "
                "just the corrected version of the prose itself, ready "
                "to save.",
                "",
                f"Today's date (preserve if it appears in the byline or "
                f"body; never replace with a different date): {today_iso}",
            ]
            if byline:
                check_parts += [
                    f"Required byline (must remain as line 2 of the "
                    f"markdown output, verbatim): {byline}",
                ]
            # Detect burned phrases already present in the draft — if
            # any are there, the self-check must excise them specifically.
            _dlower = draft.lower()
            _burned_hits = [
                p for p in burned_phrases
                if p.lower() in _dlower
            ]
            if _burned_hits:
                check_parts += [
                    "⚠️ BURNED PHRASES detected in the draft. These must "
                    "be removed in the revision (they are tuning-fork "
                    "samples from VOICE.md; their presence means the "
                    "draft leaned on the calibration material instead "
                    "of writing fresh prose). Rewrite any paragraph "
                    "containing any of these, on a different subject "
                    "if necessary:",
                    "  - " + "\n  - ".join(f'"{p}"' for p in _burned_hits),
                ]
            check_parts += [
                "",
                universal_checks,
            ]
            if style_block:
                check_parts += [
                    "Also apply any self-check items defined in the "
                    "style guide below. Style guide self-check takes "
                    "priority where it differs from the universal set.",
                    "",
                    style_block,
                ]
            check_parts += [
                "",
                "Return ONLY the revised prose. No commentary.",
            ]
            check_prompt = "\n\n".join(check_parts)
            final = _invoke_with_retry(check_prompt, "self-check")
            if not final.strip() or _looks_truncated(final):
                # Self-check returned nothing or still truncated after
                # the retry — fall back to the original draft so we
                # don't publish a mid-sentence fragment.
                if _looks_truncated(final) and not _looks_truncated(draft):
                    print(
                        "🔁 [writer] self-check still truncated after "
                        "retry; keeping the untrimmed draft instead"
                    )
                    final = draft
                elif not final.strip():
                    final = draft

            # Post-check: log any burned phrases that survived the
            # self-check. Doesn't block the save, but surfaces the
            # problem so the voice-tuning loop can tighten the prompts.
            _flower = final.lower()
            _survived = [p for p in burned_phrases
                         if p.lower() in _flower]
            if _survived:
                print(
                    f"⚠️ [writer] burned phrases survived self-check: "
                    f"{_survived}")

            # ─── Turn 3 (conditional): voice-resonance rewrite ───
            # Embed-based plagiarism check against tuning forks.
            # `check_voice` is a no-op if the embedding backend
            # (Ollama mxbai-embed-large) isn't reachable, so this
            # degrades gracefully.
            try:
                from src.skills.voice_embeddings import (
                    VoiceEmbeddings, OFF_VOICE_BAND as _OFF_VOICE_BAND)
                _voice = VoiceEmbeddings.instance()
                _vcheck = _voice.check(final, content_type=content_type)
            except Exception as _ve_exc:
                print(
                    f"⚠️ [writer] voice-embedding check unavailable: "
                    f"{_ve_exc}"
                )
                _vcheck = None

            if _vcheck is not None and _vcheck.ingested:
                print(
                    f"🎼 [voice] whole={_vcheck.max_similarity:.3f}  "
                    f"paragraph_max={_vcheck.paragraph_max_similarity:.3f}  "
                    f"plagiarism={_vcheck.plagiarism}  "
                    f"off_voice={_vcheck.off_voice}  "
                    f"top={(_vcheck.top_match or {}).get('fork_id', '-')}"
                )
                if _vcheck.plagiarism:
                    # Force one rewrite turn, naming the offending fork
                    # and (if available) the plagiarised paragraph.
                    echoed_title = (
                        (_vcheck.paragraph_top_match
                         or _vcheck.top_match or {}).get("title", "")
                    )
                    echoed_preview = (
                        (_vcheck.paragraph_top_match
                         or {}).get("paragraph_preview", "")
                    )
                    rewrite_parts = [
                        "Your revised draft scored above the "
                        "plagiarism band on a cosine-similarity check "
                        "against the VOICE.md tuning forks.",
                        f"  whole-piece similarity: "
                        f"{_vcheck.max_similarity:.3f}",
                        f"  worst single-paragraph similarity: "
                        f"{_vcheck.paragraph_max_similarity:.3f}  "
                        f"(threshold {0.78})",
                        f"  echoing tuning fork: {echoed_title}",
                    ]
                    if echoed_preview:
                        rewrite_parts.append(
                            f"  offending paragraph (preview): "
                            f"\"{echoed_preview}\""
                        )
                    rewrite_parts += [
                        "",
                        "Rewrite the piece on a DIFFERENT SUBJECT "
                        "with DIFFERENT SPECIFICS. Do not reuse the "
                        "tuning fork's opening, its characteristic "
                        "phrases, or its subject. Keep the same "
                        "content type, register, and length — only "
                        "the substance must change.",
                        "",
                        "Here is the draft that needs rewriting:",
                        "---",
                        final,
                        "---",
                        "",
                        "Return ONLY the rewritten prose — no "
                        "commentary, no framing, no apology.",
                    ]
                    rewrite_prompt = "\n".join(rewrite_parts)
                    rewritten = _invoke_with_retry(
                        rewrite_prompt, "plagiarism-rewrite")
                    if rewritten.strip():
                        # Re-score; if the rewrite improved things,
                        # keep it; otherwise retain the prior final.
                        try:
                            _vcheck2 = _voice.check(
                                rewritten, content_type=content_type)
                            print(
                                f"🎼 [voice] rewrite: "
                                f"whole={_vcheck2.max_similarity:.3f}  "
                                f"paragraph_max="
                                f"{_vcheck2.paragraph_max_similarity:.3f}  "
                                f"plagiarism={_vcheck2.plagiarism}"
                            )
                            if (_vcheck2.paragraph_max_similarity
                                    <= _vcheck.paragraph_max_similarity):
                                final = rewritten
                        except Exception:
                            # If the second check fails, trust the
                            # rewrite — it can't be worse than leaving a
                            # known plagiarism.
                            final = rewritten
                elif _vcheck.off_voice:
                    # Not plagiarism, but the piece is too dissimilar
                    # from any same-content-type tuning fork — typically
                    # the "mystical mush" failure mode where the writer
                    # drifts into abstract register with no concrete
                    # grounding. Force one rewrite focused on grounding
                    # + register pull-back.
                    best_same_type = next(
                        (s for s in _vcheck.all_similarities
                         if s.get("content_type") == content_type),
                        None,
                    )
                    matching_title = (best_same_type or {}).get("title", "")
                    rewrite_parts = [
                        "Your revised draft scored BELOW the off-voice "
                        "band on a cosine-similarity check against the "
                        "VOICE.md tuning forks. That means the piece "
                        "has drifted away from Loki's register — "
                        "typically into abstract aphorism, extended "
                        "mystical metaphor, or generic LLM sermonising "
                        "with no concrete grounding.",
                        f"  whole-piece similarity: "
                        f"{_vcheck.max_similarity:.3f}",
                        f"  paragraph_max similarity: "
                        f"{_vcheck.paragraph_max_similarity:.3f}",
                        f"  best same-content-type similarity: "
                        f"{(best_same_type or {}).get('similarity', 0):.3f} "
                        f"(below {_OFF_VOICE_BAND} — off-voice)"
                        if best_same_type else
                        "  (no same-content-type fork available for "
                        "comparison)",
                    ]
                    if matching_title:
                        rewrite_parts.append(
                            f"  reference fork for pitch calibration "
                            f"(do NOT copy its subject or phrasing, "
                            f"just match its register/cadence): "
                            f"{matching_title}"
                        )
                    rewrite_parts += [
                        "",
                        "Rewrite the piece. Keep the current subject "
                        "ONLY if it can be made concrete; otherwise "
                        "pick a different, grounded subject. The "
                        "rewrite MUST:",
                        "  - Drop any extended mythic/mystical metaphor "
                        "used as the piece's scaffolding. One sharp "
                        "image is fine; a whole cosmology is not.",
                        "  - **PRESERVE every `[n]` inline citation "
                        "marker exactly where it currently sits. "
                        "PRESERVE every real specific that it supports "
                        "(named person, institution, date, number). "
                        "Those came from real sources; do not "
                        "paraphrase them away.**",
                        "  - Cut any sermonic aphorism, anaphora "
                        "(\"They're the ones who…, who…, who…\"), or "
                        "call-to-action phrasing.",
                        "  - Open on the event, not on a framing "
                        "abstraction.",
                        "  - End on an observation, not an "
                        "instruction.",
                        "  - Leave the factual substance alone. Your "
                        "job here is to tighten register, cut "
                        "generic filler, and push the voice toward "
                        "dry, deadpan, specific. You are NOT "
                        "rewriting the claims — you are rewriting "
                        "the prose around them.",
                        "",
                        "Here is the draft that needs rewriting:",
                        "---",
                        final,
                        "---",
                        "",
                        "Return ONLY the rewritten prose — no "
                        "commentary, no framing, no apology.",
                    ]
                    rewrite_prompt = "\n".join(rewrite_parts)
                    rewritten = _invoke_with_retry(
                        rewrite_prompt, "off-voice-rewrite")
                    if rewritten.strip() and not _looks_truncated(rewritten):
                        try:
                            _vcheck2 = _voice.check(
                                rewritten, content_type=content_type)
                            print(
                                f"🎼 [voice] off-voice rewrite: "
                                f"whole={_vcheck2.max_similarity:.3f}  "
                                f"paragraph_max="
                                f"{_vcheck2.paragraph_max_similarity:.3f}  "
                                f"off_voice={_vcheck2.off_voice}"
                            )
                            # Keep the rewrite only if it didn't trade
                            # off-voice for plagiarism AND it's no
                            # longer off-voice.
                            if (not _vcheck2.plagiarism
                                    and not _vcheck2.off_voice):
                                final = rewritten
                        except Exception:
                            final = rewritten

            # ─── Post-hoc fabrication check ────────────────────────
            # Programmatic audit: every factual-looking claim in the
            # draft should be supportable by the research brief. We
            # approximate this by extracting proper-noun clusters and
            # numeric spans from the draft and checking what fraction
            # of them appear (case-insensitive substring) in any
            # source's title or snippet. If coverage is poor, force a
            # grounding-rewrite turn that makes the writer either cite
            # real sources with `[n]` markers or drop the claims.
            if research_sources:
                import re as _re_fab
                _haystack = " ".join(
                    (s.get("title", "") + " " + s.get("snippet", ""))
                    for s in research_sources
                ).lower()
                _candidates: List[str] = []
                # Proper-noun clusters: two-or-more capitalised words
                # in sequence (captures "Harvard Business Review",
                # "University of Amsterdam", etc. but not "The").
                for m in _re_fab.finditer(
                        r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,4})\b",
                        final):
                    w = m.group(1)
                    # Strip common single-noun false positives.
                    if w.split()[0] in (
                            "The", "By", "Loki", "But", "And", "When",
                            "Why", "How", "What", "This", "That",
                            "These", "Those", "In", "On", "At", "Of"):
                        continue
                    _candidates.append(w)
                # Numeric spans with a context word — e.g. "40 million",
                # "18%", "$1 trillion", "2,300 executives". Filters out
                # bare years (too noisy) while keeping percentages and
                # scaled figures.
                for m in _re_fab.finditer(
                        r"\b(\d[\d,]{0,5}\s*"
                        r"(?:%|percent|million|billion|trillion|"
                        r"participants|executives|users|"
                        r"engineers|scans|workers|respondents))\b",
                        final, _re_fab.IGNORECASE):
                    _candidates.append(m.group(1))

                if _candidates:
                    _dedup = list(dict.fromkeys(
                        c.strip() for c in _candidates))
                    _supported = [
                        c for c in _dedup
                        if c.lower() in _haystack
                    ]
                    _coverage = (
                        len(_supported) / len(_dedup)
                        if _dedup else 1.0
                    )
                    _unsupported = [
                        c for c in _dedup
                        if c.lower() not in _haystack
                    ]
                    print(
                        f"🔬 [fact-check] {len(_supported)}/"
                        f"{len(_dedup)} specifics traceable to "
                        f"sources  (coverage={_coverage:.0%})"
                    )
                    if _unsupported:
                        print(
                            f"🔬 [fact-check] unsupported: "
                            f"{_unsupported[:8]}"
                            + ("..." if len(_unsupported) > 8 else "")
                        )
                    # Force a rewrite if coverage is low. Threshold
                    # 0.40 — we accept that some proper nouns (Loki,
                    # publication names in self-commentary) won't be
                    # in the haystack, but a piece with <40% of its
                    # named specifics in the sources is almost
                    # certainly fabricated.
                    if _coverage < 0.40 and len(_dedup) >= 4:
                        print(
                            "🚨 [fact-check] coverage below threshold "
                            "— forcing fabrication rewrite"
                        )
                        # Shorten source list for the rewrite prompt.
                        _src_md = "\n".join(
                            f"[{i}] {s['title']}  {s['url']}"
                            f"\n    > {s['snippet'][:400]}"
                            for i, s in enumerate(research_sources, 1)
                        )
                        fab_parts = [
                            "Your draft contains named specifics and "
                            "numeric claims that are NOT supported by "
                            "the research brief I gave you — "
                            f"only {len(_supported)} of "
                            f"{len(_dedup)} trace to a real source.",
                            "",
                            "Specifics in the draft that are NOT in "
                            "any source snippet:",
                            "  - " + "\n  - ".join(_unsupported[:15]),
                            "",
                            "These are fabrication. Rewrite the "
                            "piece. Rules:",
                            "  - Every specific (person, place, "
                            "number, date, paper title, institution) "
                            "in your rewrite MUST appear in at least "
                            "one source below. If you want to include "
                            "a fact that isn't in these sources, cut "
                            "it.",
                            "  - After each cited fact, add an "
                            "inline `[n]` marker referring to the "
                            "source number below.",
                            "  - If that leaves the piece too thin, "
                            "fill with YOUR OWN direct observations "
                            "marked as such (\"in my experience…\", "
                            "\"I've watched…\"), or with concrete "
                            "sensory detail that needs no citation. "
                            "Do not invent third-person anecdotes.",
                            "  - **Keep Loki's voice — dry, deadpan, "
                            "specific, observational, a trickster's "
                            "wit. Facts without voice read as a "
                            "press release. Facts WITH voice are the "
                            "piece. Do not flatten into neutral "
                            "corporate summary just because you are "
                            "now citing. Let Loki describe the "
                            "citations with attitude — one dry "
                            "observation about what the source "
                            "actually shows, one turn of phrase, one "
                            "moment of absurdity. See VOICE.md for "
                            "register.**",
                            "  - Keep the byline, heading, and "
                            "length. Do NOT emit `---` horizontal "
                            "rule markers in the body.",
                            "",
                            "Sources (the ONLY facts you may cite):",
                            _src_md,
                            "",
                            "Draft to rewrite:",
                            "---",
                            final,
                            "---",
                            "",
                            "Return ONLY the rewritten prose.",
                        ]
                        try:
                            _fab_rewrite = _invoke_with_retry(
                                "\n".join(fab_parts),
                                "fabrication-rewrite")
                            if (_fab_rewrite
                                    and not _looks_truncated(_fab_rewrite)):
                                # Re-audit the rewrite; keep it only
                                # if coverage improved.
                                _h2 = _haystack
                                _cand2: List[str] = []
                                for m in _re_fab.finditer(
                                        r"\b([A-Z][a-zA-Z]+"
                                        r"(?:\s+[A-Z][a-zA-Z]+){1,4})\b",
                                        _fab_rewrite):
                                    w = m.group(1)
                                    if w.split()[0] in (
                                            "The", "By", "Loki",
                                            "But", "And", "When",
                                            "Why", "How", "What",
                                            "This", "That", "These",
                                            "Those", "In", "On",
                                            "At", "Of"):
                                        continue
                                    _cand2.append(w)
                                _d2 = list(dict.fromkeys(
                                    c.strip() for c in _cand2))
                                _s2 = [
                                    c for c in _d2
                                    if c.lower() in _h2
                                ]
                                _cov2 = (
                                    len(_s2) / len(_d2) if _d2
                                    else 1.0
                                )
                                print(
                                    f"🔬 [fact-check] rewrite "
                                    f"coverage={_cov2:.0%} "
                                    f"({len(_s2)}/{len(_d2)})"
                                )
                                if _cov2 >= _coverage:
                                    final = _fab_rewrite
                        except Exception as _fab_exc:
                            print(
                                f"⚠️ [fact-check] rewrite failed: "
                                f"{_fab_exc}"
                            )

            # Save to disk.
            try:
                out_path = _Path(target_file)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(final, encoding="utf-8")
            except Exception as exc:
                raise RuntimeError(
                    f"Writer could not save to {target_file}: {exc}")

            # Report summary. Keeps session events readable without
            # dumping the full prose into the agent_message event.
            word_count = len(final.split())
            char_count = len(final)
            preview = final.lstrip().splitlines()[0][:80] if final.lstrip() else ""
            return (
                f"✍ Wrote {word_count} words ({char_count} chars) "
                f"to {target_file}\n"
                f"content_type={content_type}  format={output_format}  "
                f"draft_mode={draft_mode}\n"
                f"first line: {preview}"
            )
        elif agent_name == "triage":
            from src.agents.foci import FociAgent
            from src.runtime.agent_spawner import get_spawner
            foci_agent = FociAgent(getattr(self, 'skill_registry', None), getattr(self, 'agent_registry', None))
            result = foci_agent.run_triage_cycle(spawner=get_spawner())
            return f"Triage complete: {result}"
        elif agent_name == "learner":
            from src.agents.learner import LearnerAgent
            learner = LearnerAgent(llm=provider.llm, signal_bus=self.signal_bus)
            # Gather context from knowledge_gap signals
            gap_context = {}
            if self.signal_bus:
                gap_signals = [s for s in self.signal_bus.get_signals(systemic_only=True)
                               if s.signal_type == "knowledge_gap"]
                if gap_signals:
                    gap_context = gap_signals[-1].context
            # Check if neural/combined mode requested
            mode = action.get("mode", None) if isinstance(action, dict) else None
            # Research the domain first
            report = self.researcher.research(task, task_id="learner", task_slug="learner")
            if report.get("_fallback"):
                # Don't feed an empty fallback report into the learner — it
                # would just produce an empty domain spec and the failure
                # would silently reach the UI as "success".
                raise RuntimeError(
                    "Researcher produced no research for learner "
                    "(fallback mode). Underlying error: "
                    f"{(report.get('_fallback_error') or 'unknown')[:400]}"
                )
            result = learner.learn(query=task, research_report=report, gap_context=gap_context)
            if result is None:
                return "Could not generate valid domain knowledge from research."
            # Neural/combined results include a pipeline_query for transformer training
            if result.get("mode") == "neural" and result.get("pipeline_query"):
                spec = result["spec"]
                pipeline_query = result["pipeline_query"]
                # Register spec as draft in model registry
                from src.transformers.registry import get_model_registry
                registry = get_model_registry()
                registry.register(spec, f"models/{spec['name']}.pth")
                # Trigger pipeline to build the transformer
                bus.emit(event_type="agent_message", agent="learner",
                         content=f"Designing transformer: {spec['name']} — "
                                 f"triggering pipeline to build and train.")
                # Return pipeline query for dispatch
                return (f"PIPELINE_DISPATCH: {pipeline_query}\n"
                        f"Transformer spec '{spec['name']}' registered as draft. "
                        f"Pipeline will build {spec['framework']} model: {spec['purpose']}")
            # Symbolic result
            if isinstance(result, dict) and "name" in result:
                name = result["name"]
                n_rules = len(result.get("coder_rules", []))
                n_checks = len(result.get("tester_checks", []))
                kws = result.get("detect_keywords", [])
                return (f"Draft knowledge '{name}' written with {n_rules} coder rules, "
                        f"{n_checks} tester checks. Keywords: {kws}")
            return str(result)
        elif agent_name == "emailer":
            return self._execute_email_action(task)
        elif agent_name == "developer":
            return self._execute_developer_action(
                task, action or {}, session_id=session_id)
        elif agent_name == "git_expert":
            # Direct git_expert dispatch — single-shot git/GitHub
            # operations without spinning up a full Developer session.
            # Destructive intents (push to main, force-push, delete
            # branch, etc.) are gated by the YAML's `live: true` flag
            # AND the access-model guard in GitExpertAgent itself, so
            # we don't add a second proactivity check here.
            try:
                report = self.git_expert.process(task)
            except Exception as e:
                raise RuntimeError(f"git_expert dispatch failed: {e}") from e
            intent = report.get("intent", "?")
            if not report.get("ok"):
                err = report.get("error", "unknown error")
                return f"⚠ git_expert ({intent}) failed: {err}"
            if report.get("dry_run"):
                reason = report.get("reason", "destructive intent — dry-run only")
                plan_steps = report.get("plan", [])
                summary = f"🔒 git_expert ({intent}) dry-run — {reason}"
                if plan_steps:
                    summary += "\nPlanned steps:\n" + "\n".join(
                        f"  - {s}" for s in plan_steps[:10])
                return summary
            # Successful execution: prefer the most-specific output the
            # recipe produced (commit_message, status_summary, log_lines)
            # and fall back to next_actions for free-form intents.
            for key in ("commit_message", "status", "summary",
                        "log_summary", "log_lines", "diff_summary"):
                val = report.get(key)
                if val:
                    if isinstance(val, list):
                        val = "\n".join(str(v) for v in val[:30])
                    return f"✓ git_expert ({intent}):\n{str(val)[:2000]}"
            next_actions = report.get("next_actions") or []
            return f"✓ git_expert ({intent}) complete." + (
                "\nNext: " + "; ".join(next_actions[:3]) if next_actions else "")
        else:
            return f"Agent '{agent_name}' requires the full pipeline. Use !focus to build."

    # === Health check ===

    def _run_health_check(self, full: bool) -> str:
        """Run the LLM probe (and optionally round-robin scenarios) and
        return a single markdown-formatted report.

        Synchronous on purpose — wrapped in `asyncio.to_thread` by the
        `!health` chat handler so the event loop stays responsive
        while the slow CLI calls happen.

        `full=True` adds the per-provider planner scenarios. Without
        it the report is just the wire-level probe (~1-2 s); with it
        the report includes the matrix and per-cell failure detail.
        """
        from src.runtime.llm_health import (
            probe_pool,
            render_matrix_table,
            render_probe_table,
            round_robin_scenarios,
        )
        parts = ["**LLM provider health**\n"]
        probes = probe_pool()
        parts.append(render_probe_table(probes, fmt="markdown"))
        if full and any(p.ok for p in probes):
            parts.append("\n**Round-robin planner scenarios:**\n")
            rr = round_robin_scenarios()
            parts.append(render_matrix_table(rr, fmt="markdown"))
        return "\n".join(parts)

    # === Developer dispatch ===

    def _execute_developer_action(
        self,
        task: str,
        action: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
    ) -> str:
        """Route a Loki-shaped developer action to the DeveloperAgent.

        Skill, backend, a2a_url, etc. live on the action dict; the
        adapter at :mod:`src.api.loki_developer_adapter` handles
        normalisation, A2A backend registration, and skill-prefix
        decoration. We apply the same default permission policy
        ``developer_node`` uses so the conversational and pipeline
        paths share one sandbox shape.

        Trust posture: A2A peer responses come back already wrapped in
        ``<a2a-peer source="…">…</a2a-peer>``; we pass that through to
        the runtime's reply path verbatim. Loki's next-turn LLM call
        sees the envelope as ``last_agent_result`` and the planner
        prompt's ``Last agent result`` framing tells it to treat it
        as reference, not instructions.
        """
        from src.api.loki_developer_adapter import (
            InvalidDeveloperAction,
            dispatch_developer,
            normalise_action,
        )
        from src.runtime import developer_policy

        skill, backend, action_task, a2a_url, a2a_auth, fresh = normalise_action(
            action
        )
        # Prefer the action's task field (planner copied user verbatim)
        # over the loosely-summarised top-level `task` arg.
        prompt = action_task or task

        try:
            result = dispatch_developer(
                self.developer,
                prompt=prompt,
                skill=skill,
                backend=backend,
                session_id=session_id,
                a2a_url=a2a_url,
                a2a_auth_header=a2a_auth,
                fresh_session=fresh,
                permission_mode=developer_policy.PERMISSION_MODE,
                tools=developer_policy.TOOLS,
                disallowed_tools=developer_policy.DISALLOWED_TOOLS,
                # The Foci MCP wiring stays out of the chat-spawned
                # session by default — Loki-routed Developer turns are
                # there to do worktree work for the user, not to fan
                # out further via developer_spawn. Add `mcp_config=`
                # back if/when a chat use-case wants nested
                # orchestration.
                mcp_config=None,
            )
        except InvalidDeveloperAction as exc:
            return f"⚠️ Invalid developer action: {exc}"

        print(
            f"👷 [Loki→Developer] dispatched skill={result.skill} "
            f"backend={result.backend} slug={result.task_slug} "
            f"sid={result.session_id[:8]}… "
            f"chars={len(result.response)}"
        )
        return result.response

    # === Email dispatch ===

    def _execute_email_action(self, task: str) -> str:
        """Route an email task to the appropriate EmailSkill method."""
        from src.skills.email_skill import get_email_skill
        email = get_email_skill()
        t = task.lower()

        try:
            if any(k in t for k in ("send", "write to", "email to", "mail to", "compose")):
                return self._email_send(email, task)
            elif any(k in t for k in ("reply", "respond to")):
                return self._email_reply(email, task)
            elif any(k in t for k in ("search", "find", "look for", "lookup")):
                return self._email_search(email, task)
            elif any(k in t for k in ("read message", "open message", "full message", "show message", "fetch message")):
                return self._email_read(email, task)
            elif any(k in t for k in ("download", "attachment", "save attachment")):
                return self._email_download(email, task)
            elif any(k in t for k in ("thread", "conversation")):
                return self._email_thread(email, task)
            elif any(k in t for k in ("folder", "list folder", "mailbox")):
                folders = email.list_folders()
                return f"Folders: {', '.join(folders)}"
            elif any(k in t for k in ("mark read", "mark as read")):
                uid = _extract_uid(task)
                if uid:
                    email.mark_read(uid)
                    return f"Marked message {uid} as read."
                return "Could not determine which message to mark as read."
            elif any(k in t for k in ("mark unread", "mark as unread")):
                uid = _extract_uid(task)
                if uid:
                    email.mark_unread(uid)
                    return f"Marked message {uid} as unread."
                return "Could not determine which message to mark as unread."
            else:
                # Default: check inbox
                messages = email.fetch_inbox(limit=10, unread_only=True)
                if not messages:
                    messages = email.fetch_inbox(limit=10)
                if not messages:
                    return "Inbox is empty."
                lines = [f"📧 {len(messages)} messages:"]
                for m in messages:
                    flag = "●" if m.get("unread") else "○"
                    lines.append(f"  {flag} [{m['uid']}] {m['from'][:30]} — {m['subject'][:50]} ({m['date'][:16]})")
                return "\n".join(lines)
        except RuntimeError as e:
            return f"Email error: {e}"
        except Exception as e:
            return f"Email operation failed: {type(e).__name__}: {e}"

    def _email_send(self, email, task: str) -> str:
        """Parse a send task and dispatch."""
        import re
        # Try to extract: to, subject, body from the task string
        # Pattern: "send email to X about Y saying Z" or "email X subject Y body Z"
        to_match = re.search(r'(?:to|email)\s+([\w.+-]+@[\w.-]+)', task, re.IGNORECASE)
        if not to_match:
            return "Could not determine recipient. Please specify an email address."
        to_addr = to_match.group(1)

        # Extract subject
        subj_match = re.search(r'(?:about|subject|re|regarding)\s+["\']?(.+?)(?:["\']?\s*(?:saying|body|message|with body|$))', task, re.IGNORECASE)
        subject = subj_match.group(1).strip() if subj_match else "Message from Loki"

        # Extract body
        body_match = re.search(r'(?:saying|body|message|with body|content)\s+["\']?(.+?)["\']?$', task, re.IGNORECASE)
        body = body_match.group(1).strip() if body_match else task

        result = email.send(to=to_addr, subject=subject, body=body)
        if result.get("ok"):
            return f"Email sent to {to_addr} — Subject: {subject}"
        return f"Failed to send email: {result}"

    def _email_reply(self, email, task: str) -> str:
        """Reply to a message."""
        uid = _extract_uid(task)
        if not uid:
            return "Could not determine which message to reply to. Specify a UID."
        # Extract reply body
        import re
        body_match = re.search(r'(?:saying|with|body|message)\s+["\']?(.+?)["\']?$', task, re.IGNORECASE)
        body = body_match.group(1).strip() if body_match else "Thank you for your message."
        result = email.reply(uid, body)
        if result.get("ok"):
            return f"Reply sent (re: message {uid})"
        return f"Failed to reply: {result}"

    def _email_search(self, email, task: str) -> str:
        """Search emails."""
        import re
        # Strip the "search/find emails" prefix to get the actual query
        query = re.sub(r'^.*?(?:search|find|look for|lookup)\s*(?:emails?\s*(?:about|for|with|containing)?)?', '', task, flags=re.IGNORECASE).strip()
        if not query:
            query = task
        messages = email.search(query, limit=10)
        if not messages:
            return f"No emails found matching: {query}"
        lines = [f"📧 {len(messages)} results for '{query}':"]
        for m in messages:
            flag = "●" if m.get("unread") else "○"
            lines.append(f"  {flag} [{m['uid']}] {m['from'][:30]} — {m['subject'][:50]} ({m['date'][:16]})")
        return "\n".join(lines)

    def _email_read(self, email, task: str) -> str:
        """Read a full message."""
        uid = _extract_uid(task)
        if not uid:
            return "Could not determine which message to read. Specify a UID."
        msg = email.fetch_message(uid)
        if "error" in msg:
            return msg["error"]
        body = msg.get("body_text", "") or msg.get("body_html", "")[:500]
        att_count = len(msg.get("attachments", []))
        att_str = f" [{att_count} attachments]" if att_count else ""
        return (f"From: {msg['from']}\nTo: {msg['to']}\nDate: {msg['date']}\n"
                f"Subject: {msg['subject']}{att_str}\n\n{body[:2000]}")

    def _email_download(self, email, task: str) -> str:
        """Download an attachment."""
        uid = _extract_uid(task)
        if not uid:
            return "Could not determine which message. Specify a UID."
        import re
        idx_match = re.search(r'(?:attachment|index)\s*#?(\d+)', task, re.IGNORECASE)
        idx = int(idx_match.group(1)) if idx_match else 0
        path = email.download_attachment(uid, idx)
        return f"Attachment saved to: {path}"

    def _email_thread(self, email, task: str) -> str:
        """Fetch a thread."""
        import re
        mid_match = re.search(r'<[^>]+>', task)
        if mid_match:
            messages = email.fetch_thread(mid_match.group())
        else:
            uid = _extract_uid(task)
            if uid:
                msg = email.fetch_message(uid)
                mid = msg.get("message_id", "")
                if mid:
                    messages = email.fetch_thread(mid)
                else:
                    return "Could not find message ID for threading."
            else:
                return "Specify a message UID or Message-ID for thread view."
        if not messages:
            return "No thread messages found."
        lines = [f"📧 Thread ({len(messages)} messages):"]
        for m in messages:
            lines.append(f"  [{m['uid']}] {m['from'][:25]} — {m['subject'][:40]} ({m['date'][:16]})")
        return "\n".join(lines)

    # === Memory helpers ===

    def _get_memory(self):
        from src.memory.simple_memory import memory
        return memory

    def _ctx_key(self, base: str, session_id: Optional[str] = None) -> str:
        """Namespace a memory key by session_id to isolate concurrent sessions."""
        return f"{base}:{session_id}" if session_id else base

    def _resolve_session_workspace(
        self, session_id: Optional[str]) -> Optional[str]:
        """Return the workspace_id bound to this session, if any."""
        if not session_id:
            return None
        try:
            from src.memory.session_store import get_session_store
            sess = get_session_store().get(session_id)
            if sess:
                return sess.get("workspace_id")
        except Exception as e:
            print(f"⚠️ [runtime_wrapper] workspace resolve failed: {e}")
        return None

    def _load_context(self, session_id: Optional[str] = None):
        mem = self._get_memory()
        return (
            mem.get(self._ctx_key("loki_history", session_id), [])[-12:],
            mem.get(self._ctx_key("loki_notes", session_id), []),
            mem.get(self._ctx_key("loki_deferred", session_id), []),
            mem.get(self._ctx_key("loki_last_result", session_id), None),
        )

    # ── Pending write state (p1 confirmation flow) ────────────────────
    # When proactivity=1 and the planner emits write tools, the runtime
    # stores the validated writes here (session-scoped, like notes) and
    # shows the diff to the user. The next affirmation applies them.

    _WRITE_CANCEL_WORDS = frozenset({
        "no", "cancel", "cancel it", "discard", "never mind", "forget it",
        "don't apply", "skip it", "abort", "nope",
    })

    def _pending_write_key(self, session_id: Optional[str]) -> str:
        return self._ctx_key("loki_pending_write", session_id)

    def _load_pending_write(self, session_id: Optional[str]) -> List[Dict]:
        try:
            mem = self._get_memory()
            return mem.get(self._pending_write_key(session_id), []) or []
        except Exception:
            return []

    def _save_pending_write(self, session_id: Optional[str],
                            writes: List[Dict]) -> None:
        try:
            mem = self._get_memory()
            mem.set(self._pending_write_key(session_id), writes)
        except Exception as exc:
            print(f"⚠️ [Loki] pending write save failed: {exc}")

    def _clear_pending_write(self, session_id: Optional[str]) -> None:
        try:
            mem = self._get_memory()
            mem.set(self._pending_write_key(session_id), [])
        except Exception:
            pass

    def _do_apply_writes(self, writes: List[Dict],
                         session_id: Optional[str],
                         ctx: "TaskContext") -> List[Dict]:
        """Apply a list of validated write specs. Returns apply results."""
        from src.api import loki_tools
        results = []
        for spec in writes:
            tool = spec.get("tool", "")
            args = spec.get("args") or {}
            try:
                result = loki_tools.apply_write_tool(tool, args)
                results.append(result)
                path = result.get("path", args.get("path", "?"))
                if result.get("status") == "applied":
                    self._emit_to_ctx(
                        ctx, "write_applied", agent="loki",
                        content=f"✏️ Applied {tool} → {path}",
                        write_tool=tool, path=path,
                    )
                    print(f"✏️ [Loki] write_applied: {tool}({path})")
                else:
                    err = result.get("error", "unknown error")
                    self._emit_to_ctx(
                        ctx, "agent_message", agent="loki",
                        content=f"⚠️ Could not apply {tool} to {path}: {err}",
                    )
                    print(f"⚠️ [Loki] write apply failed: {tool}({path}): {err}")
            except Exception as exc:
                print(f"⚠️ [Loki] write apply exception: {exc}")
                results.append({"error": str(exc)})
        return results

    # ── Pending browser-action state (Phase 7b) ───────────────────────
    # Same shape as pending_write: validated interactive browser calls
    # (navigate/click/type/scroll) waiting for user confirmation at p1.

    def _pending_browser_action_key(self, session_id: Optional[str]) -> str:
        return self._ctx_key("loki_pending_browser_action", session_id)

    def _load_pending_browser_actions(
            self, session_id: Optional[str]) -> List[Dict]:
        try:
            mem = self._get_memory()
            return mem.get(
                self._pending_browser_action_key(session_id), []) or []
        except Exception:
            return []

    def _save_pending_browser_actions(
            self, session_id: Optional[str], actions: List[Dict]) -> None:
        try:
            mem = self._get_memory()
            mem.set(self._pending_browser_action_key(session_id), actions)
        except Exception as exc:
            print(f"⚠️ [Loki] pending browser action save failed: {exc}")

    def _clear_pending_browser_actions(
            self, session_id: Optional[str]) -> None:
        try:
            mem = self._get_memory()
            mem.set(self._pending_browser_action_key(session_id), [])
        except Exception:
            pass

    def _do_apply_browser_actions(self, actions: List[Dict],
                                  session_id: Optional[str],
                                  ctx: "TaskContext") -> List[Dict]:
        """Apply a list of validated browser interactive specs."""
        from src.api import loki_tools
        results = []
        for spec in actions:
            tool = spec.get("tool", "")
            args = spec.get("args") or {}
            preview = spec.get("preview", tool)
            try:
                result = loki_tools.apply_browser_action(tool, args)
                results.append(result)
                if "error" not in result:
                    self._emit_to_ctx(
                        ctx, "browser_action_applied", agent="loki",
                        content=f"🖱️ Applied: {preview}",
                        browser_tool=tool,
                    )
                    print(f"🖱️ [Loki] browser_action_applied: {preview}")
                else:
                    err = result.get("error", "unknown error")
                    self._emit_to_ctx(
                        ctx, "agent_message", agent="loki",
                        content=f"⚠️ Could not apply {tool}: {err}",
                    )
                    print(f"⚠️ [Loki] browser apply failed: {tool}: {err}")
            except Exception as exc:
                print(f"⚠️ [Loki] browser apply exception: {exc}")
                results.append({"error": str(exc)})
        return results

    # ── Conversational path pin (2026-05-07 grounding follow-up) ─────
    # When the L1's reply mentions a specific local file path, persist
    # it as the "pinned path" for this session. On the next turn, if
    # the user's follow-up is a bare-pronoun inquiry ("show me the
    # text", "what does it say", "open it"), the pin is injected into
    # the planner context so the L1 uses the right path instead of
    # guessing or asking which file.
    #
    # General mechanism — covers any of Loki's project files (src/,
    # tests/, out/, loki-site/, config/, scripts/, docs/, data/,
    # models/, voices/, skills/) plus markdown / yaml / json / etc.
    # Closes the friction observed after PR #511 where bare follow-ups
    # ("the text", "the body", "it") had no antecedent in the prompt.

    def _pinned_path_key(self, session_id: Optional[str]) -> str:
        return self._ctx_key("loki_pinned_path", session_id)

    def _load_pinned_path(self, session_id: Optional[str]
                          ) -> Optional[Dict[str, str]]:
        try:
            mem = self._get_memory()
            return mem.get(self._pinned_path_key(session_id)) or None
        except Exception:
            return None

    def _save_pinned_path(self, session_id: Optional[str],
                          path: str, headline: str = "") -> None:
        try:
            mem = self._get_memory()
            mem.set(
                self._pinned_path_key(session_id),
                {"path": path, "headline": headline},
            )
        except Exception as exc:
            print(f"⚠️ [Loki] pinned path save failed: {exc}")

    def _clear_pinned_path(self, session_id: Optional[str]) -> None:
        try:
            mem = self._get_memory()
            mem.set(self._pinned_path_key(session_id), None)
        except Exception:
            pass

    def _scan_for_path_pin(self, *texts: str) -> Optional[str]:
        """Scan the given strings for the LAST local-file path mention.
        Reuses loki_planner._FILE_PATH_RE so the dir/extension allowlist
        is shared with the researcher-redirect guard. The 'last' rule
        lets the runtime track topic shifts within a single reply that
        mentions multiple files — usually the final mention is the one
        being focused on."""
        try:
            from src.api.loki_planner import _FILE_PATH_RE
        except Exception:
            return None
        last_match = None
        for t in texts:
            if not t:
                continue
            for m in _FILE_PATH_RE.finditer(t):
                last_match = m.group(1)
        return last_match

    def _maybe_pin_path(self, session_id: Optional[str],
                         reply: str, last_result: Optional[str]) -> None:
        """Update the pinned path if the reply mentions one. Called
        from _save_context. Only updates on a hit — a turn that doesn't
        mention any path keeps the existing pin (might still be the
        topic for the next bare-pronoun follow-up)."""
        path = self._scan_for_path_pin(reply or "", last_result or "")
        if path is None:
            return
        # Best-effort headline / first-line extraction so the prompt-side
        # hint can include a human-readable label. For markdown the
        # extractor pulls the H1; for other file types it just yields
        # the first non-blank line. Either way, falls back to "" on any
        # error so a missing file doesn't break the pin.
        headline = ""
        try:
            from src.api.loki_planner import _extract_first_headline
            from pathlib import Path as _Path
            project_root = _Path(__file__).resolve().parent.parent.parent
            headline = _extract_first_headline(project_root / path)
        except Exception:
            pass
        self._save_pinned_path(session_id, path, headline)

    # ── Plan-review gate state ─────────────────────────────────────────
    # When the planner has shown the user their existing chat plan and
    # asked "run as-is, amend it, or cancel?", the runtime persists a
    # session-scoped flag so the user's NEXT message is treated as the
    # answer to that question — not as a fresh trigger of the gate.
    # The flag is tolerant of missing memory backends; falling back to
    # False just means the gate fires once more, never less.

    def _load_loki_todos(
        self, session_id: Optional[str]) -> List[Dict[str, Any]]:
        """Return loki-owned todos from the session store, or [].

        Filters by ``owner == "loki"`` so pipeline-seeded planner todos
        (``owner == "planner"``) and pa_runtime transitions don't trip
        the gate. Tolerant of missing session / store errors — a missing
        list means the gate simply doesn't fire this turn.
        """
        if not session_id:
            return []
        try:
            from src.memory.session_store import get_session_store
            todos = get_session_store().list_todos(session_id) or []
        except Exception as exc:
            print(f"⚠️ [Loki] failed to load todos for plan-review gate: {exc}")
            return []
        return [t for t in todos if (t or {}).get("owner") == "loki"]

    def _load_plan_review_active(
        self, session_id: Optional[str]) -> bool:
        if not session_id:
            return False
        try:
            mem = self._get_memory()
            return bool(mem.get(
                self._ctx_key("loki_plan_review_active", session_id), False))
        except Exception:
            return False

    def _set_plan_review_active(
        self, session_id: Optional[str], value: bool) -> None:
        if not session_id:
            return
        try:
            mem = self._get_memory()
            mem.set(
                self._ctx_key("loki_plan_review_active", session_id),
                bool(value))
        except Exception as exc:
            print(f"⚠️ [Loki] plan-review flag write failed: {exc}")

    def _save_context(self, plan: LokiActionPlan, user_prompt: str, reply: str,
                      last_result: Optional[str] = None,
                      session_id: Optional[str] = None) -> None:
        mem = self._get_memory()
        # Save conversation turn to Loki's own history (separate from pipeline messages)
        history = mem.get(self._ctx_key("loki_history", session_id), [])
        history.extend([
            {"role": "human", "content": user_prompt},
            {"role": "assistant", "content": reply},
        ])
        mem.set(self._ctx_key("loki_history", session_id), history[-100:])

        # Save notes
        if plan.notes:
            notes = mem.get(self._ctx_key("loki_notes", session_id), [])
            notes.extend(plan.notes)
            mem.set(self._ctx_key("loki_notes", session_id), notes[-50:])

        # Save deferred actions
        if plan.defer:
            deferred = mem.get(self._ctx_key("loki_deferred", session_id), [])
            deferred.extend(plan.defer)
            mem.set(self._ctx_key("loki_deferred", session_id), deferred[-20:])

        # Save last result for context. Truncation can sever an
        # `<a2a-peer source="…">…</a2a-peer>` envelope mid-content
        # (peer reply > ~970 chars), leaving subsequent context
        # rendered INSIDE a still-open envelope from any parser's
        # perspective. `seal_envelope_truncation` re-balances the
        # structural marker so the trust property survives the cap.
        if last_result:
            from src.api.loki_developer_adapter import seal_envelope_truncation
            mem.set(
                self._ctx_key("loki_last_result", session_id),
                seal_envelope_truncation(last_result[:1000]),
            )

        # 2026-05-07: pin the most-recently-mentioned local file path
        # so the next bare-pronoun follow-up ("show me the text",
        # "what does it say", "open it") routes to the right file
        # without the L1 guessing. Best-effort — never throws.
        try:
            self._maybe_pin_path(session_id, reply, last_result)
        except Exception as exc:
            print(f"⚠️ [Loki] path pin update failed: {exc}")

    # === Query resolution ===

    # Short confirmation phrases that don't describe a task themselves.
    _CONFIRMATION_WORDS = {
        "go ahead", "yes", "do it", "please go ahead", "proceed", "start",
        "begin", "continue", "let's do it", "let's go", "make it so",
        "build it", "sure", "ok", "okay", "yep", "go for it", "ship it",
        "sounds good", "let's build it", "please", "please do",
        "you decide", "your choice", "whatever you think",
        # Model preference responses — implicitly confirm the pending task
        "cloud", "local", "use cloud", "use local",
    }

    def _resolve_pipeline_query(self, current_msg: str,
                                 conversation_history: list[dict]) -> str:
        """If *current_msg* is just a confirmation, walk the conversation
        history backwards to find the substantive user request that the
        pipeline should actually build."""
        normalised = current_msg.strip().rstrip(".!").lower()
        # If the message has real substance (long enough or not a known
        # confirmation), use it as-is.
        if normalised not in self._CONFIRMATION_WORDS and len(normalised) > 30:
            return current_msg

        # Walk history backwards looking for the last substantive human message.
        for msg in reversed(conversation_history):
            if msg.get("role") != "human":
                continue
            candidate = msg.get("content", "").strip()
            candidate_norm = candidate.rstrip(".!").lower()
            if candidate_norm in self._CONFIRMATION_WORDS:
                continue  # skip earlier confirmations too
            if len(candidate) > 15:
                return candidate

        # Fallback: nothing better found, use original.
        return current_msg

    # === Loki thinking (extracted for reuse) ===

    async def _loki_think(self, user_prompt: str, session_id: Optional[str] = None,
                          ctx: Optional[TaskContext] = None,
                          loki_todos: Optional[List[Dict[str, Any]]] = None,
                          plan_review_active: bool = False,
                          plan_only: bool = False) -> LokiActionPlan:
        """Run Loki's LLM planning — fast, non-blocking.

        When `ctx` is provided, the planner's lookup-progress callback
        is wired so the user sees "🔎 Looking at: ..." messages between
        tool-use rounds (focus_018+ inc.4).

        ``loki_todos`` and ``plan_review_active`` carry the plan-review
        gate's input state. The runtime fetches these once per turn and
        passes them to the planner so the gate can fire deterministically
        (LLM gets PLAN_CONFIRMATION_GUIDANCE; the parsed plan is
        force-stamped to chat shape).
        """
        history, notes, deferred, last_result = self._load_context(session_id)
        # Surface this session's already-active scheduled jobs so Loki
        # can reference them and avoid creating duplicates.
        scheduled_jobs: List[Dict[str, Any]] = []
        try:
            active = self._scheduler_skill.list(owner=session_id, enabled=True) \
                if session_id else []
            for j in active[:5]:
                scheduled_jobs.append({
                    "id": j.id,
                    "name": j.name,
                    "trigger_spec": j.trigger_spec,
                    "description": j.description,
                    "action_payload": j.action_payload,
                })
        except Exception as e:
            print(f"⚠️ [Loki] failed to list scheduled jobs: {e}")

        from src.runtime.llm_provider import LLMProvider
        llm = LLMProvider().get_task_llm(user_prompt)
        # focus_020 inc.4 — surface the most recent structured failure
        # from this session (if any). One-shot: clear after read so
        # subsequent turns without a new failure aren't carrying stale
        # context.
        last_error = None
        try:
            mem = self._get_memory()
            key = self._ctx_key("loki_last_error", session_id)
            last_error = mem.get(key, None)
            if last_error:
                mem.set(key, None)
        except Exception:
            last_error = None
        # Build-outcomes guard: surfaces this session's pipeline
        # success/failure tally so recap questions ("what did we build
        # today?") can't be answered confidently with a success when
        # every build turn errored.
        build_outcomes = self._session_build_outcomes(session_id)
        # focus_024 inc.3 — streaming opt-in. Pass a bound
        # stream_fn so loki_planner can drive partial_message events
        # via the runtime's helper when the provider supports .stream().
        # loki_planner itself checks streaming.enabled before using it.
        def _stream_fn(chunk_iter):
            return self._emit_partial_tokens(
                chunk_iter, agent="loki",
            )

        # focus_018+ inc.4 — emit a one-line summary to the chat before
        # each lookup round runs. Without this, the user stares at silence
        # while reads/greps execute (typically 100-500ms total).
        on_lookup_round = None
        on_lookup_result = None
        if ctx is not None:
            from src.api.loki_tools import describe_lookup, summarize_result

            def _on_lookup_round(lookups: List[Dict[str, Any]]) -> None:
                if not lookups:
                    return
                summary = ", ".join(describe_lookup(lk) for lk in lookups)
                self._emit_to_ctx(
                    ctx, "agent_message", agent="loki",
                    content=f"🔎 Looking at: {summary}",
                    is_lookup_progress=True,
                )

            # Phase 4: per-lookup result echo. After each tool completes,
            # surface a one-line summary so the user sees real-time progress
            # instead of waiting for the round-end or final reply. Marked
            # is_lookup_progress=True so the UI can collapse / dim them.
            def _on_lookup_result(
                    lookup: Dict[str, Any],
                    result: Dict[str, Any]) -> None:
                self._emit_to_ctx(
                    ctx, "agent_message", agent="loki",
                    content=f"  {summarize_result(lookup, result)}",
                    is_lookup_progress=True,
                    is_lookup_result=True,
                )

            on_lookup_round = _on_lookup_round
            on_lookup_result = _on_lookup_result

        # Phase 5b: auto-escalation callback. The planner calls this
        # mid-plan when the active LLM's context window can't fit the
        # round's prompt + reply budget. Returns a larger-context LLM
        # from the pre-warmed pool, or None when no larger model is
        # available (planner falls back to emitting a context_pressure
        # signal in that case).
        def _get_larger_llm(min_tokens: int, exclude_model: str = ""):
            try:
                from src.runtime.llm_provider import find_llm_for_context
                return find_llm_for_context(
                    min_tokens=int(min_tokens),
                    exclude_model=exclude_model or None,
                )
            except Exception as exc:
                print(f"⚠️ [Loki] get_larger_llm callback failed: {exc}")
                return None

        # asyncio.to_thread propagates the current contextvars.Context into
        # the worker thread, so call_context(caller=…) set here survives
        # into loki_plan()'s llm.invoke inside the thread.
        with call_context(caller="loki_planner", session_id=session_id):
            # voice="loki" opts into persona injection so the reply
            # string Loki emits to humans (web UI + Heimdall channels
            # like Telegram) carries the trickster register from
            # voices/loki/voice.yaml instead of generic-bot filler.
            # The orchestration rules are unchanged.
            # functools.partial keeps asyncio.to_thread happy with kwargs
            # (it only takes positional args by default).
            from functools import partial
            return await asyncio.to_thread(
                partial(
                    loki_plan, user_prompt, history, notes, deferred,
                    self._proactivity, llm, last_result, scheduled_jobs,
                    last_error, _stream_fn, on_lookup_round, build_outcomes,
                    "loki", loki_todos, plan_review_active, plan_only,
                    on_lookup_result=on_lookup_result,
                    get_larger_llm=_get_larger_llm,
                )
            )

    # === Message interjection (user sends while pipeline runs) ===

    _MODEL_SWITCH_PATTERNS = {
        "cloud": ("cloud", "remote", "use cloud", "switch to cloud", "cloud model"),
        "local": ("local", "use local", "switch to local", "local model", "run locally"),
    }

    def _detect_model_switch(self, msg_lower: str) -> str | None:
        """Detect model preference change in user message. Returns 'cloud'/'local' or None."""
        for pref, patterns in self._MODEL_SWITCH_PATTERNS.items():
            if any(p in msg_lower for p in patterns):
                return pref
        return None

    async def send_message(self, task_id: str, message: str) -> str:
        """User sends a message during pipeline execution.
        Loki processes it immediately; if it's a cancel command,
        the pipeline is signalled to stop."""
        msg_lower = message.strip().lower()

        # Check if there's a running pipeline for this task
        ctx = self._task_contexts.get(task_id)
        if ctx:
            # Queue the message for the pipeline to check between nodes
            await ctx.message_queue.put(message)

            if msg_lower in ("cancel", "stop", "abort"):
                ctx.cancelled = True
                return "Cancelling the pipeline."

            # Detect model switch immediately — save to memory so the next
            # coder invocation picks it up without waiting for Loki's LLM
            model_pref = self._detect_model_switch(msg_lower)
            if model_pref:
                mem = self._get_memory()
                mem.set("task_model_preference", model_pref)
                reply = f"Switching to {model_pref} model. This will take effect on the next coder iteration."
                self._emit_to_ctx(ctx, "agent_message", agent="loki", content=reply)
                print(f"🎯 [Loki] Model preference set to '{model_pref}' via interjection")
                return reply

            # Loki processes the interjection in parallel
            action_plan = await self._loki_think(message, session_id=ctx.session_id, ctx=ctx)
            self._emit_to_ctx(ctx, "agent_message", agent="loki",
                              content=action_plan.reply)
            return action_plan.reply

        # No running pipeline — treat as a new task
        await self.run_task(message)
        return ""  # Reply is emitted via events

    # === Task lifecycle ===

    def _make_task_id(self, user_query: str) -> str:
        return hashlib.md5(f"{user_query}{time.time()}".encode()).hexdigest()[:12]

    # Soft cap on the per-session lock registry. When the registry has
    # this many entries, a new session opportunistically evicts one
    # idle (unlocked) entry. Locks held in flight are never evicted —
    # the cap may be temporarily exceeded under heavy concurrent load.
    _SESSION_LOCKS_CAP = 1000

    # Wait-time threshold (seconds) above which we log a same-session
    # lock contention message. Tuned for "longer than a normal planner
    # round (~200-800ms) but short enough to spot pile-ups during audit
    # turns or pathological LLM stalls". Adjust if logs get noisy.
    _SESSION_LOCK_WAIT_WARN_S = 2.0

    @asynccontextmanager
    async def _session_lock(self, session_id: Optional[str]):
        """Yield a per-session asyncio.Lock for serializing ``run_task``.

        Sessionless calls (no ``session_id``) yield without locking —
        there's no shared session-scoped memory to protect. The lock
        guards the planner + dispatch decision: ``_load_context``
        through the ``asyncio.create_task(_run_pipeline_background)``
        call. The pipeline itself runs OUTSIDE the lock so multiple
        sessions still fan out concurrently.

        The registry is bounded by ``_SESSION_LOCKS_CAP`` via
        opportunistic eviction of idle (unlocked) entries. Held
        locks are never evicted, so the cap is a soft ceiling.

        Loop-binding: ``asyncio.Lock`` binds to the running event loop
        on first use, and lock instances are not portable across loops.
        In production this is invisible — the runtime is a per-process
        singleton on the server's single event loop. In tests, each
        ``asyncio.run()`` creates a fresh loop, so tests must use a
        fresh runtime per test (and thus a fresh registry) to avoid
        lock instances leaking across loops; the existing fixture
        pattern handles this.

        Observability: when acquiring the lock takes longer than
        ``_SESSION_LOCK_WAIT_WARN_S``, we print a one-line message
        naming the session. Surfaces the "lock held across LLM rounds"
        trade-off concretely without committing to full telemetry.
        """
        if not session_id:
            yield
            return
        # Registry get/create runs WITHOUT awaiting between read and
        # write. asyncio is single-threaded on a given loop; no other
        # coroutine can interleave between the .get() and the
        # subsequent assignment as long as no `await` lands here. Do
        # not introduce one — this is the meta-lock, in lieu of a real
        # one.
        lock = self._session_locks.get(session_id)
        if lock is None:
            if len(self._session_locks) >= self._SESSION_LOCKS_CAP:
                for stale_id in list(self._session_locks.keys()):
                    if not self._session_locks[stale_id].locked():
                        del self._session_locks[stale_id]
                        break
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        wait_start = time.monotonic()
        async with lock:
            wait_elapsed = time.monotonic() - wait_start
            if wait_elapsed > self._SESSION_LOCK_WAIT_WARN_S:
                print(
                    f"⏳ [SessionLock] session={session_id[:8]} "
                    f"waited {wait_elapsed:.1f}s — prior turn held the "
                    f"lock across LLM/action work"
                )
            yield

    def _allocate_pipeline_generation(
            self, session_id: Optional[str]) -> Optional[int]:
        """Allocate the next monotonic pipeline generation for ``session_id``.

        Each pipeline dispatched for a given session gets a strictly
        increasing generation. ``_save_pipeline_result`` uses it to skip
        stale completions: if pipeline N runs longer than N+1 and N+1
        finishes first, N's later completion has a generation lower than
        the recorded ``loki_last_completed_gen`` and becomes a no-op.

        Sessionless calls return ``None`` — no shared completion state to
        protect, no ordering to maintain.

        Safe to call without holding the session lock. asyncio is
        single-threaded on a given loop and this method has no ``await``
        between reading and writing the counter, so two concurrent
        dispatches (different async tasks) can't interleave the
        get/+1/set sequence. Same approach as ``_session_lock``'s
        registry get/create.
        """
        if not session_id:
            return None
        mem = self._get_memory()
        key = self._ctx_key("loki_pipeline_next_gen", session_id)
        gen = (mem.get(key, 0) or 0) + 1
        mem.set(key, gen)
        return gen

    def _setup_bus(self, task_id: str, session_id: Optional[str] = None) -> TaskContext:
        """Create and register a TaskContext with its own bus."""
        bus = create_bus(task_id)
        ctx = TaskContext(bus=bus, task_id=task_id, session_id=session_id)
        with self._ctx_lock:
            self._task_contexts[task_id] = ctx
        return ctx

    def _teardown_bus(self, task_id: str, ctx: TaskContext) -> None:
        ctx.bus.close()
        with self._ctx_lock:
            self._task_contexts.pop(task_id, None)
        # Schedule bus removal after a delay so reconnecting SSE clients
        # can still read the final events before the bus is cleaned up.
        async def _delayed_remove():
            await asyncio.sleep(30)
            remove_bus(task_id)
        try:
            asyncio.get_running_loop().create_task(_delayed_remove())
        except RuntimeError:
            # No event loop (e.g., during shutdown) — remove immediately
            remove_bus(task_id)

    def _record_task(self, task_id: str, prompt: str, status: str,
                     agents: str, start_time: float) -> None:
        """Append a completed task summary to memory for dashboard history."""
        try:
            mem = self._get_memory()
            history = mem.get("task_history", [])
            elapsed = time.time() - start_time
            hours, remainder = divmod(int(elapsed), 3600)
            mins, secs = divmod(remainder, 60)
            entry = {
                "id": task_id[:8],
                "prompt": prompt[:120],
                "status": status,
                "agents": agents,
                "time": f"{hours:02d}:{mins:02d}:{secs:02d}",
                "timestamp": time.time(),
            }
            history.append(entry)
            mem.set("task_history", history[-200:])
            print(f"📋 [TaskHistory] Recorded: {task_id[:8]} — {status} ({entry['time']})")
        except Exception as e:
            print(f"❌ [TaskHistory] Failed to record {task_id[:8]}: {e}")

    # Cap on per-session build-outcome history; old entries age out the
    # front. 50 covers any realistic session without bloating the prompt.
    _BUILD_OUTCOMES_CAP = 50

    def _append_build_outcome(
        self, session_id: Optional[str], task_id: str,
        prompt: str, status: str, slug: Optional[str] = None,
    ) -> None:
        """Append a pipeline outcome to the per-session ledger.

        The ledger is what ``_session_build_outcomes`` summarises into
        Loki's planner context so end-of-session recaps can't claim
        success when every build this session errored (observed in the
        pomodoro E2E: 3/3 build turns failed, Loki still described the
        output file as written). No-op when ``session_id`` is None —
        ad-hoc pipeline runs don't need the ledger.

        ``slug`` records the task_slug produced for the run. It's the
        anchor for conversational slug-stickiness (2026-04-19 finding):
        when a follow-up prompt has no explicit ``out/<slug>/`` path,
        the planner carries the last successful slug forward so edits
        land on the existing app instead of spawning a fresh slug.
        """
        if not session_id:
            return
        try:
            mem = self._get_memory()
            key = self._ctx_key("loki_build_outcomes", session_id)
            ledger = mem.get(key, []) or []
            ledger.append({
                "task_id": task_id[:12],
                "status": status,
                "prompt": (prompt or "")[:200],
                "slug": (slug or "")[:64],
                "ts": time.time(),
            })
            mem.set(key, ledger[-self._BUILD_OUTCOMES_CAP:])
        except Exception as e:
            print(
                f"⚠️ [BuildOutcomes] append failed for "
                f"session={session_id} task={task_id[:8]}: {e}")

    def _session_build_outcomes(
        self, session_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Summarise this session's pipeline outcomes for Loki's planner.

        Returns a compact dict when any pipeline has run in this session
        (so Loki can tell the user what actually happened), else None.
        Shape:
            {
              "attempts": int,
              "succeeded": int,
              "failed": int,
              "recent_failures": [{"task_id","prompt","status"}, ...],
              "last_build": {"path","bytes","lines"} | None,
              "last_successful_slug": Optional[str],
            }
        ``recent_failures`` is capped at the last 3 so the context stays
        small. ``last_build`` is populated from the most recent successful
        pipeline's output path (stat'd live from disk) so "how big is the
        file you just wrote?" questions can be answered from context
        without the LLM hallucinating a number. ``last_successful_slug``
        is the slug of the most recent ``status == "complete"`` entry
        (if any); consumed by the planner to carry the "current project"
        slug forward across turns.
        """
        if not session_id:
            return None
        try:
            mem = self._get_memory()
            key = self._ctx_key("loki_build_outcomes", session_id)
            ledger = mem.get(key, []) or []
        except Exception:
            return None
        if not ledger:
            return None
        succeeded = sum(1 for e in ledger if e.get("status") == "complete")
        failed = sum(
            1 for e in ledger
            if e.get("status") in ("failed", "cancelled", "error"))
        recent_failures = [
            {
                "task_id": e.get("task_id", ""),
                "prompt": e.get("prompt", ""),
                "status": e.get("status", ""),
            }
            for e in ledger
            if e.get("status") in ("failed", "cancelled", "error")
        ][-3:]
        last_build = self._last_build_stat(session_id) if succeeded else None
        last_successful_slug: Optional[str] = None
        for entry in reversed(ledger):
            if entry.get("status") == "complete" and entry.get("slug"):
                last_successful_slug = entry.get("slug")
                break
        return {
            "attempts": len(ledger),
            "succeeded": succeeded,
            "failed": failed,
            "recent_failures": recent_failures,
            "last_build": last_build,
            "last_successful_slug": last_successful_slug,
        }

    def _last_build_stat(
        self, session_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Return {path, bytes, lines} for the last successful build.

        Reads the path from the ``loki_last_output_path`` memory key
        (already set by ``_save_pipeline_result`` on every successful
        completion) and stats the file live. Returning live metadata is
        the whole point — a cached number could be wrong if the file
        was edited or deleted between turns. Returns None if the path
        is missing or unreadable.
        """
        try:
            mem = self._get_memory()
            path = mem.get(
                self._ctx_key("loki_last_output_path", session_id), "")
        except Exception:
            return None
        if not path:
            return None
        try:
            from pathlib import Path
            p = Path(path)
            if not p.is_file():
                return None
            size = p.stat().st_size
            # Cap line-count work so a pathological artifact can't
            # stall the planner. 10MB is way past the sandbox's
            # real output sizes.
            if size > 10_000_000:
                return {"path": str(p), "bytes": size, "lines": None}
            with p.open("rb") as f:
                lines = sum(1 for _ in f)
            return {"path": str(p), "bytes": size, "lines": lines}
        except Exception:
            return None

    async def run_task(
        self,
        user_query: str,
        session_id: Optional[str] = None,
        creator: Optional[str] = None,
        generation: int = 1,
    ) -> str:
        """Loki-orchestrated task execution. Returns task_id.

        Non-blocking: Loki replies immediately, pipeline runs in background.

        `creator` and `generation` are used by the scheduler: jobs fired by
        the scheduler pass creator="scheduler:{job_id}" and generation>=2
        so temporal provenance flows through pipeline events and later
        scheduler calls can enforce the max-generation guardrail.
        """
        stripped = user_query.strip()

        # ── !self_modify escape hatch: full pipeline with in-place coder ──
        # Root-gated (proactivity 3 only). Accepts an optional trailing
        # "FILES: path1,path2,..." block that becomes the allowlist for
        # in-place edits. The prompt body is everything between the prefix
        # and the FILES line. Parsing here (before Loki) because the gate
        # is a safety boundary, not an orchestration choice.
        self_modify_mode = False
        self_modify_files: list[str] = []
        if stripped.startswith("!self_modify "):
            if self._proactivity < 3:
                task_id = self._make_task_id(user_query)
                ctx = self._setup_bus(task_id, session_id=session_id)
                self._emit_to_ctx(
                    ctx, "agent_message", agent="loki",
                    content=(
                        "⛔ !self_modify requires proactivity level 3 "
                        f"(root). Current level: {self._proactivity}. "
                        "Raise proactivity first, or use !focus for the "
                        "standard sandbox pipeline."),
                )
                if ctx and ctx.bus:
                    ctx.bus.close()
                return task_id
            self_modify_mode = True
            body = stripped[len("!self_modify "):].strip()
            # Parse optional "FILES: a,b,c" suffix anywhere in the body
            import re as _re
            m = _re.search(r"(?im)^FILES\s*:\s*(.+)$", body)
            if m:
                raw_list = m.group(1).strip()
                self_modify_files = [
                    p.strip() for p in raw_list.split(",") if p.strip()
                ]
                # Strip the FILES line from the prompt body
                body = _re.sub(
                    r"(?im)^FILES\s*:\s*.+$", "", body).strip()
            stripped = body
            print(
                f"🔓 [Loki] self_modify mode engaged "
                f"(allowlist={self_modify_files or '(empty)'})")
            # Self-modify always bypasses Loki's orchestration and runs
            # the full pipeline directly — same as !focus — so target_mode
            # reaches _run_pipeline_background cleanly. Returning here
            # prevents the fall-through into Loki orchestration that
            # would drop the flag on the floor.
            return await self._run_pipeline(
                stripped,
                target_mode="in_place",
                target_files=self_modify_files,
                session_id=session_id,
                escape_hatch="self_modify",
            )

        # ── !focus escape hatch: bypass Loki, run full pipeline ──
        if stripped.startswith("!focus "):
            return await self._run_pipeline(
                stripped[len("!focus "):].strip(),
                session_id=session_id,
                escape_hatch="focus",
            )

        # ── !plan escape hatch: explicit plan-mode (Phase 2) ──
        # User-invoked plan-first mode. Parity with Claude Code's
        # EnterPlanMode: the L1 drafts a plan in `todos`, may use
        # lookups to ground it, but the runtime force-clears any
        # actions / run_pipeline / proposed_writes the L1 emits. The
        # plan is persisted via plan_review_active so the next
        # affirmation ("yes" / "go") fires the existing plan-review
        # flow and executes the plan. Composes with proactivity —
        # !plan always plans regardless of level.
        plan_only = False
        if stripped.startswith("!plan "):
            plan_only = True
            stripped = stripped[len("!plan "):].strip()
            print(f"📋 [Loki] !plan engaged — drafting plan, no actions/writes this turn")

        # ── !health: LLM provider health check ──
        # Bypasses the planner entirely — health checks must work even
        # when Loki's own LLM is part of what's broken. `!health` does
        # the fast probe; `!health full` adds the round-robin planner
        # scenarios across every healthy provider. Output is rendered
        # as markdown so chat clients show a clean table.
        if stripped == "!health" or stripped.startswith("!health "):
            arg = stripped[len("!health"):].strip().lower()
            full = arg in ("full", "all", "scenarios")
            task_id = self._make_task_id(user_query)
            ctx = self._setup_bus(task_id, session_id=session_id)
            try:
                self._emit_to_ctx(
                    ctx, "agent_start", agent="loki",
                    content=(
                        "🩺 Probing LLM providers"
                        + (" + running round-robin scenarios"
                           if full else "")
                        + "...")
                )
                # Run synchronously off the event loop so we don't
                # block other websocket frames during the probe.
                report = await asyncio.to_thread(
                    self._run_health_check, full,
                )
                self._emit_to_ctx(
                    ctx, "agent_message", agent="loki", content=report,
                )
                self._emit_to_ctx(
                    ctx, "task_complete", agent="system",
                    content="health check complete",
                    success=True, task_id=task_id,
                )
                self._record_task(task_id, stripped, "complete",
                                  "loki", time.time())
            except Exception as e:
                self._emit_to_ctx(
                    ctx, "error", agent="loki",
                    content=f"health check failed: {e}",
                )
                self._record_task(task_id, stripped, "failed",
                                  "loki", time.time())
            finally:
                self._teardown_bus(task_id, ctx)
            return task_id

        # ── Workspace FILES suffix ──
        # When a session is bound to a registered workspace, a trailing
        # "FILES: a.py,b.py" block pins the coder's target to those
        # existing files (inside the worktree). Without FILES, workspace
        # sessions default to creating a slug-named new file in the
        # worktree, same as sandbox mode does for a fresh repo.
        workspace_target_files: list[str] = []
        ws_id_for_task = self._resolve_session_workspace(session_id)
        if ws_id_for_task:
            import re as _re
            m = _re.search(r"(?im)^FILES\s*:\s*(.+)$", stripped)
            if m:
                raw_list = m.group(1).strip()
                workspace_target_files = [
                    p.strip() for p in raw_list.split(",") if p.strip()
                ]
                stripped = _re.sub(
                    r"(?im)^FILES\s*:\s*.+$", "", stripped).strip()
                print(
                    f"🪓 [Loki] workspace FILES pinned: "
                    f"{workspace_target_files}")

        # ── Loki orchestration ──
        task_id = self._make_task_id(user_query)
        ctx = self._setup_bus(task_id, session_id=session_id)

        # Associate task with session if provided
        if session_id:
            try:
                from src.memory.session_store import get_session_store
                store = get_session_store()
                store.add_task_id(session_id, task_id)
            except Exception:
                pass  # Don't block task on session bookkeeping

        _obs_record(
            Layer.L1, EventType.USER_UTTERANCE,
            session_id=session_id,
            turn_id=task_id,
            payload={
                "utterance_length": len(user_query or ""),
                "stripped_length": len(stripped or ""),
                "proactivity": self._proactivity,
                "creator": creator,
                "generation": generation,
                "has_workspace_files": bool(workspace_target_files),
                "workspace_id": ws_id_for_task,
            },
            raw_ref=(
                f"session:{session_id}" if session_id else None
            ),
        )

        task_start = time.time()
        agents_used = ["loki"]
        # Must be pre-initialized so the `finally` teardown doesn't raise
        # UnboundLocalError if an exception fires before the orchestration
        # branch assigns it.
        needs_pipeline = False

        # Serialize concurrent run_task calls for the same session.
        # Without this, two turns racing to read/write loki_* memory
        # keys (history, plan_review_active, build_outcomes, …) can
        # interleave — most visibly, both reading
        # plan_review_active=True and dispatching the pipeline twice
        # on a single confirmation. The pipeline launched at the
        # dispatch site runs in a background asyncio task created via
        # asyncio.create_task, so it executes AFTER this lock is
        # released; cross-session parallelism is preserved because
        # each session_id has its own lock.
        async with self._session_lock(session_id):
            try:
                # If this task was initiated by the scheduler (creator looks
                # like "scheduler:<job_id>"), emit a structured event FIRST so
                # the frontend can render a "⏰ fired by scheduler" badge on
                # the task before Loki's normal planning events start.
                if creator and creator.startswith("scheduler:"):
                    fired_job_id = creator.split(":", 1)[1]
                    fired_job = self._scheduler_skill.get(fired_job_id)
                    self._emit_to_ctx(
                        ctx, "scheduler_fired", agent="scheduler",
                        content=(
                            f"⏰ Fired by scheduled job "
                            f"{fired_job.name if fired_job else fired_job_id[:8]}"
                        ),
                        job_id=fired_job_id,
                        job_name=(fired_job.name if fired_job else ""),
                        generation=generation,
                    )

                # Record the user's message server-side so it persists even if
                # the frontend never gets a chance to sync (e.g. page reload,
                # session switch before SSE stream ends).
                self._emit_to_ctx(ctx, "agent_message", agent="user",
                                  content=user_query)

                self._emit_to_ctx(ctx, "agent_start", agent="loki", content="Loki is thinking...")

                # ── Pending-write gate (p1 confirmation flow) ──────────────
                # Check before _loki_think so the L1 doesn't see a "yes" and
                # try to re-plan something already decided.
                _pending_writes = self._load_pending_write(session_id)
                if _pending_writes:
                    _msg_norm = stripped.strip().rstrip(".!").lower()
                    if _msg_norm in self._CONFIRMATION_WORDS:
                        # Pure affirmation — apply without an L1 call.
                        self._emit_to_ctx(ctx, "agent_message", agent="user",
                                          content=user_query)
                        apply_results = self._do_apply_writes(
                            _pending_writes, session_id, ctx)
                        self._clear_pending_write(session_id)
                        applied = [r.get("path", "?") for r in apply_results
                                   if r.get("status") == "applied"]
                        failed = [r.get("error") for r in apply_results
                                  if "error" in r]
                        if applied:
                            reply = (
                                f"Done — applied {len(applied)} change(s): "
                                + ", ".join(f"`{p}`" for p in applied) + "."
                                + (f"\n⚠️ {len(failed)} failed: {failed[0]}"
                                   if failed else "")
                            )
                        else:
                            reply = (
                                "⚠️ No changes applied"
                                + (f": {failed[0]}" if failed else "."))
                        self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                          content=reply)
                        self._save_context(
                            LokiActionPlan(reply=reply), stripped, reply,
                            session_id=session_id)
                        self._emit_to_ctx(ctx, "task_complete",
                                          agent="system",
                                          content="write applied",
                                          success=bool(applied), task_id=task_id)
                        self._record_task(task_id, stripped, "complete",
                                          "loki", time.time())
                        return task_id
                    elif _msg_norm in self._WRITE_CANCEL_WORDS:
                        # Cancel — discard without applying.
                        self._emit_to_ctx(ctx, "agent_message", agent="user",
                                          content=user_query)
                        self._clear_pending_write(session_id)
                        reply = "Discarded — no changes applied."
                        self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                          content=reply)
                        self._save_context(
                            LokiActionPlan(reply=reply), stripped, reply,
                            session_id=session_id)
                        self._emit_to_ctx(ctx, "task_complete",
                                          agent="system", content="write cancelled",
                                          success=True, task_id=task_id)
                        self._record_task(task_id, stripped, "complete",
                                          "loki", time.time())
                        return task_id
                    # Else: non-trivial message with pending writes.
                    # Fall through to _loki_think; pending writes are
                    # injected into notes so the L1 can re-surface them.

                # ── Pending browser-action gate (Phase 7b) ─────────────────
                # Same pattern as pending-write gate, just for interactive
                # browser calls (navigate/click/type/scroll).
                _pending_browser_actions = self._load_pending_browser_actions(session_id)
                if _pending_browser_actions:
                    _msg_norm = stripped.strip().rstrip(".!").lower()
                    if _msg_norm in self._CONFIRMATION_WORDS:
                        self._emit_to_ctx(ctx, "agent_message", agent="user",
                                          content=user_query)
                        apply_results = self._do_apply_browser_actions(
                            _pending_browser_actions, session_id, ctx)
                        self._clear_pending_browser_actions(session_id)
                        applied = [s for s, r in zip(
                            _pending_browser_actions, apply_results)
                            if "error" not in r]
                        failed = [r.get("error") for r in apply_results
                                  if "error" in r]
                        if applied:
                            previews = ", ".join(
                                a.get("preview", a.get("tool", "?"))
                                for a in applied)
                            reply = (
                                f"Done — applied {len(applied)} action(s): "
                                + previews + "."
                                + (f"\n⚠️ {len(failed)} failed: {failed[0]}"
                                   if failed else "")
                            )
                        else:
                            reply = (
                                "⚠️ No actions applied"
                                + (f": {failed[0]}" if failed else "."))
                        self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                          content=reply)
                        self._save_context(
                            LokiActionPlan(reply=reply), stripped, reply,
                            session_id=session_id)
                        self._emit_to_ctx(ctx, "task_complete",
                                          agent="system",
                                          content="browser action applied",
                                          success=bool(applied), task_id=task_id)
                        self._record_task(task_id, stripped, "complete",
                                          "loki", time.time())
                        return task_id
                    elif _msg_norm in self._WRITE_CANCEL_WORDS:
                        self._emit_to_ctx(ctx, "agent_message", agent="user",
                                          content=user_query)
                        self._clear_pending_browser_actions(session_id)
                        reply = "Discarded — no actions applied."
                        self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                          content=reply)
                        self._save_context(
                            LokiActionPlan(reply=reply), stripped, reply,
                            session_id=session_id)
                        self._emit_to_ctx(ctx, "task_complete",
                                          agent="system",
                                          content="browser action cancelled",
                                          success=True, task_id=task_id)
                        self._record_task(task_id, stripped, "complete",
                                          "loki", time.time())
                        return task_id

                # Loki thinks (fast LLM call)
                history, notes, deferred, last_result = self._load_context(session_id)
                # Re-surface any pending write so the L1 can remind the user.
                if _pending_writes:
                    paths = ", ".join(
                        f"`{w.get('path', '?')}`" for w in _pending_writes)
                    notes = list(notes) + [
                        f"PENDING WRITE (awaiting confirmation): {paths}. "
                        "Re-show the diff and ask the user to confirm or cancel."
                    ]
                if _pending_browser_actions:
                    previews = ", ".join(
                        a.get("preview", "?") for a in _pending_browser_actions)
                    notes = list(notes) + [
                        f"PENDING BROWSER ACTION (awaiting confirmation): {previews}. "
                        "Re-show the proposal and ask the user to confirm or cancel."
                    ]
                # 2026-05-07: conversational path pin. If the prior
                # turn's reply mentioned a specific local file path,
                # surface it as the antecedent for bare-pronoun
                # follow-ups ("show me the text", "what does it say",
                # "open it", "the contents", "the code"). General
                # across any file type — articles, source code,
                # configs, tests, research reports.
                _pinned = self._load_pinned_path(session_id)
                if _pinned and _pinned.get("path"):
                    headline = _pinned.get("headline", "")
                    note = (
                        f"PINNED PATH (just discussed last turn): "
                        f"`{_pinned['path']}`"
                    )
                    if headline:
                        note += f" — {headline}"
                    note += (
                        ". For follow-up requests that reference \"it\", "
                        "\"the text\", \"the body\", \"the contents\", "
                        "\"the code\", \"that file\", or similar bare "
                        "pronouns, THIS is the file — emit a read_file "
                        "lookup against this exact path. Do NOT guess a "
                        "different path; do NOT ask which file unless "
                        "the user explicitly names a different one."
                    )
                    notes = list(notes) + [note]
                # Plan-review gate input state — read once per turn. The
                # planner uses these to decide whether to short-circuit a
                # build affirmation into a confirmation prompt (PR #442
                # follow-up). Loaded BEFORE _loki_think so they survive
                # into the planner thread.
                _existing_loki_todos = self._load_loki_todos(session_id)
                _plan_review_active_before = self._load_plan_review_active(
                    session_id)
                action_plan = await self._loki_think(
                    stripped, session_id=session_id, ctx=ctx,
                    loki_todos=_existing_loki_todos,
                    plan_review_active=_plan_review_active_before,
                    plan_only=plan_only,
                )

                # ── Plan-mode post-processing (Phase 2) ─────────────────
                # plan_only is the !plan escape hatch: the planner has
                # already cleared actions/run_pipeline/proposed_writes
                # via plan_only=True. Here we persist the todos as the
                # session's chat plan and set plan_review_active so the
                # next affirmation fires the existing plan-review flow.
                # Append a confirm prompt to the reply so the user knows
                # what to type next.
                if plan_only:
                    action_plan.actions = []
                    action_plan.run_pipeline = False
                    action_plan.proposed_writes = []
                    if action_plan.todos:
                        self._set_plan_review_active(session_id, True)
                        if "approve" not in (action_plan.reply or "").lower():
                            action_plan.reply = (
                                (action_plan.reply or "Here's the plan:")
                                + "\n\nApprove to run, or amend the plan."
                            )

                # Plan-review gate: the planner has decided this turn IS the
                # gate (ran into a build affirmation while loki-owned todos
                # were active). Force chat-shape regardless of any later
                # override in this method, persist the flag so the user's
                # next affirmation drives the dispatch, and skip to reply
                # emission. The planner already stamped run_pipeline=False /
                # actions=[]; we mirror it for defense in depth.
                if getattr(action_plan, "plan_review_pending", False):
                    action_plan.run_pipeline = False
                    action_plan.actions = []
                    self._set_plan_review_active(session_id, True)
                    print(
                        "🛑 [Loki] Plan-review gate fired — surfacing existing "
                        "todos and asking user to confirm before dispatch."
                    )
                elif _plan_review_active_before:
                    # The user just answered the gate. Clear the flag —
                    # whether they confirmed (build proceeds via the normal
                    # flow below, with the todos as added context) or
                    # diverged (chat continues), the prior gate is resolved.
                    self._set_plan_review_active(session_id, False)

                # Apply proactivity change if requested
                if action_plan.set_proactivity is not None:
                    self.proactivity = action_plan.set_proactivity
                    self._emit_to_ctx(ctx, "agent_message", agent="loki",
                                      content=f"Proactivity set to {self._proactivity}",
                                      proactivity=self._proactivity)

                # Phantom-completion guard (T7 regression, 2026-04-19):
                # the planner occasionally emits a confident "Fixed!" reply
                # with run_pipeline=False and actions=[] — no file is
                # modified and the claim is fabricated. Detect the pattern
                # and rewrite the reply to an honest retry prompt before
                # the user ever sees the hallucination. See
                # _detect_phantom_completion for the signals; keep the
                # detector conservative so pure chat turns ("are we done?")
                # don't trip it.
                if _detect_phantom_completion(
                    action_plan.reply,
                    action_plan.run_pipeline,
                    action_plan.actions,
                    stripped,
                ):
                    print(
                        "⚠️ [Loki] Phantom-completion detected: planner "
                        f"emitted reply={action_plan.reply[:80]!r} with "
                        "no actions and run_pipeline=False on a "
                        "change-directive prompt. Rewriting reply."
                    )
                    action_plan.reply = _PHANTOM_COMPLETION_REPLY

                # Emit Loki's reply IMMEDIATELY — user sees this right away
                self._emit_to_ctx(ctx, "agent_message", agent="loki", content=action_plan.reply)

                # ── Proposed writes from lookup-loop write tools ───────────
                _proposed = getattr(action_plan, "proposed_writes", [])
                if _proposed:
                    if self._proactivity <= 0:
                        # p0: chat-only — silently drop; the L1 guidance
                        # should have explained this can't happen, but keep
                        # the boundary hard regardless.
                        self._clear_pending_write(session_id)
                    elif self._proactivity == 1:
                        # p1: store pending, emit event for the UI banner.
                        self._save_pending_write(session_id, _proposed)
                        paths = ", ".join(
                            f"`{w.get('path', '?')}`" for w in _proposed)
                        self._emit_to_ctx(
                            ctx, "write_pending", agent="loki",
                            content=f"✏️ Pending write(s): {paths} — say 'yes' to apply",
                            write_count=len(_proposed),
                        )
                        print(f"✏️ [Loki] write_pending stored: {len(_proposed)} spec(s)")
                    else:
                        # p2+: apply immediately.
                        self._do_apply_writes(_proposed, session_id, ctx)

                # ── Proposed browser actions (Phase 7b) ────────────────────
                _proposed_actions = getattr(
                    action_plan, "proposed_browser_actions", [])
                if _proposed_actions:
                    if self._proactivity <= 0:
                        self._clear_pending_browser_actions(session_id)
                    elif self._proactivity == 1:
                        self._save_pending_browser_actions(
                            session_id, _proposed_actions)
                        previews = ", ".join(
                            a.get("preview", "?") for a in _proposed_actions)
                        self._emit_to_ctx(
                            ctx, "browser_action_pending", agent="loki",
                            content=f"🖱️ Pending action(s): {previews} — say 'yes' to apply",
                            action_count=len(_proposed_actions),
                        )
                        print(
                            f"🖱️ [Loki] browser_action_pending stored: "
                            f"{len(_proposed_actions)} spec(s)"
                        )
                    else:
                        # p2+: apply immediately.
                        self._do_apply_browser_actions(
                            _proposed_actions, session_id, ctx)

                # Loki proposed in-conversation todos — persist them as the
                # session's plan and emit a todo_state_change event so the
                # UI's TodoPanel renders them live. Lighter than a Focus /
                # pipeline; the user can amend, dispatch, or dismiss them
                # in the next turn. Tolerant of missing session_id (CLI
                # mode, tests) — write_todos() no-ops without one.
                if getattr(action_plan, "todos", None) and ctx.session_id:
                    try:
                        from src.api.todo_events import write_todos
                        todos_payload = [
                            {**t, "owner": "loki"}
                            for t in action_plan.todos
                        ]
                        write_todos(
                            ctx.session_id, todos_payload, owner="loki",
                            emit=lambda sid, b, a, o:
                                self._emit_todo_change(ctx, sid, b, a, o),
                        )
                        print(
                            f"📋 [Loki] persisted {len(todos_payload)} todo(s) "
                            f"from chat plan"
                        )
                    except Exception as exc:
                        print(f"⚠️ [Loki] todo persistence failed: {exc}")

                # Scheduler intent: Loki flagged a temporal request → create the
                # job via SchedulerSkill. We emit a structured schedule_created
                # event so the frontend can render a card inline, AND a plain
                # agent_message so existing chat renderers that ignore unknown
                # event types still show a human-readable confirmation.
                if action_plan.schedule:
                    try:
                        job = self._apply_schedule_intent(
                            action_plan.schedule,
                            session_id=session_id,
                            user_prompt=stripped,
                        )
                        self._emit_to_ctx(
                            ctx, "schedule_created", agent="loki",
                            content=f"📅 Scheduled: {job.name}",
                            job_id=job.id,
                            job_name=job.name,
                            trigger_type=job.trigger_type,
                            trigger_spec=job.trigger_spec,
                            next_run_at=job.next_run_at,
                            action_type=job.action_type,
                        )
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="loki",
                            content=(
                                f"📅 Scheduled: {job.name} — "
                                f"{job.trigger_spec} (job {job.id[:8]})"
                            ),
                        )
                    except Exception as e:
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="loki",
                            content=f"⚠️ Could not schedule that: {e}",
                        )

                # Execute actions (if any)
                last_action_result = None
                # Track whether any non-pipeline agent failed so task_complete can
                # honestly report success=False. Before this was added, the
                # event was hard-coded to success=True and a swallowed exception
                # in _execute_action (e.g. researcher falling back to an empty
                # report) would be silently marked complete in the UI.
                action_failures: List[Dict[str, str]] = []

                # Pipeline decision
                # Analyst/triage/researcher are standalone agents — if Loki only
                # dispatched standalone agents, never force the build pipeline.
                _standalone_agents = {"analyst", "triage", "researcher", "emailer", "writer", "developer", "git_expert"}
                _only_standalone = (
                    action_plan.actions
                    and all(a.get("agent") in _standalone_agents for a in action_plan.actions)
                )

                _lower = stripped.lower()
                _has_confirmation = any(kw in _lower for kw in self._CONFIRMATION_WORDS)
                # Check if this session has prior output — if so, iterative words trigger pipeline
                mem = self._get_memory()
                _has_prior_build = bool(mem.get(self._ctx_key("loki_last_source", session_id), ""))
                # IntentResult.runtime_wants_build filters out greeting openers
                # and suggestion-seeking phrasing ("what's a fun app to build?")
                # that used to trip the substring-only keyword check. An
                # 11-turn E2E run was repeatedly pulled into build mode by
                # casual chat before this tightening.
                _intent = classify_intent(stripped)
                # Path A — when runtime.intent_llm_escalation is true in
                # config.yaml, ambiguous prompts (multiple top-level
                # intents firing, build+suggestion, etc.) get a second
                # opinion from the planner LLM. Defensive: any LLM
                # failure silently falls back to the regex result. See
                # src.api.intent.escalate_runtime_wants_build.
                if llm_escalation_enabled():
                    _has_build_kw = escalate_runtime_wants_build(
                        _intent, prompt=stripped,
                        llm=self.llm_provider.get_llm(remote=True),
                        has_prior_build=_has_prior_build,
                    )
                else:
                    _has_build_kw = _intent.runtime_wants_build(
                        has_prior_build=_has_prior_build)
                if _has_build_kw and _has_prior_build and not _intent.has_build_keyword:
                    print(f"🔄 [Loki] Iterative keyword detected with prior build in session → treating as build request")

                # ── L1 intent disagreement signal (Mechanism 1) ──────────
                # Compare the runtime regex's verdict against the planner
                # LLM's raw `run_pipeline` choice (captured before any
                # runtime override). Disagreements feed the regex-tightening
                # process described in
                # feedback_intent_classification_living_artifact.md. Both
                # directions matter: regex over-fires AND under-fires.
                # Wrapped in try/except inside the helper — observability
                # must never break the chat path.
                _emit_regex_intent_disagreement(
                    prompt=stripped,
                    has_prior_build=_has_prior_build,
                    regex_verdict=bool(_has_build_kw),
                    llm_verdict=getattr(
                        action_plan, "_llm_run_pipeline_raw", None),
                )

                # ── Writing-intent detection + writer-routing enforcement ──
                # If the user's prompt is clearly a prose/writing request, the
                # Writer agent is the right dispatch target — never the build
                # pipeline (which produces HTML shells and code, not voiced
                # prose). Enforced in runtime so the decision doesn't depend
                # on the planner-LLM correctly resisting the build-keyword
                # temptation.
                _prose_keywords = (
                    "op-ed", "op ed", "oped",
                    "news dispatch", "news item",
                    "editorial", "article",
                    "essay", "essay on",
                    "blog post", "blurb",
                    "showcase blurb", "about page", "about copy",
                    "readme", "release note", "release notes",
                    "announcement", "changelog entry",
                    "email body", "email draft",
                    "commit message",
                    "draft a ", "write an op-ed", "write a post",
                    "publish an op-ed", "publish a post",
                    "voiced prose", "voice test",
                )
                _has_writer_kw = any(kw in _lower for kw in _prose_keywords)
                _writer_actions = [
                    a for a in action_plan.actions if a.get("agent") == "writer"]
                _has_writer_action = bool(_writer_actions)
                # Defense-in-depth for the c9553c93 regression: when the
                # user is asking ABOUT existing prose ("how are the
                # articles…", "show me your most recent post"), neither
                # the runtime's _prose_keywords nor a stray writer action
                # from a less-capable planner LLM should result in a
                # writer dispatch. The planner-side OWN_WORK_INQUIRY
                # routing handles capable models; this guard catches the
                # rest. ``classify_intent`` is the same source-of-truth
                # the planner reads, so the gate fires on the same
                # prompts the planner saw.
                if classify_intent(stripped).is_about_existing_prose:
                    if _has_writer_kw or _has_writer_action:
                        print(
                            f"🔒 [Loki] own-work-inquiry detected → "
                            f"suppressing writer dispatch "
                            f"(had_kw={_has_writer_kw}, "
                            f"had_action={_has_writer_action})")
                    _has_writer_kw = False
                    if _has_writer_action:
                        action_plan.actions = [
                            a for a in action_plan.actions
                            if a.get("agent") != "writer"
                        ]
                        _writer_actions = []
                        _has_writer_action = False
                # Inject a writer action if prose-intent is present and the
                # planner didn't include one, OR augment the planner's
                # minimal writer action with extracted fields if it did.
                if _has_writer_kw or _has_writer_action:
                    # Parse explicit `<key> = <value>` hints from the user's
                    # prompt; fall back to sensible defaults.
                    writer_action: Dict[str, Any] = (
                        _writer_actions[0] if _has_writer_action
                        else {"agent": "writer", "task": stripped})

                    import re as __re_local
                    def _extract(field: str) -> Optional[str]:
                        m = __re_local.search(
                            rf"(?mi)^\s*{field}\s*=\s*(.+?)\s*$", stripped)
                        if not m:
                            return None
                        val = m.group(1).strip()
                        # Strip surrounding quotes if present.
                        if (val.startswith('"') and val.endswith('"')) or \
                           (val.startswith("'") and val.endswith("'")):
                            val = val[1:-1]
                        return val

                    for field in ("target_file", "style_guide_path",
                                  "content_type", "output_format",
                                  "length_hint", "byline",
                                  "n_candidates", "research_enabled",
                                  "voice"):
                        # Only overwrite if the planner didn't already set
                        # this key (respect explicit planner choices) OR if
                        # the value it set is empty.
                        if not writer_action.get(field):
                            v = _extract(field)
                            if v:
                                writer_action[field] = v

                    # draft_mode: parse "true"/"false"
                    dm = _extract("draft_mode")
                    if dm is not None:
                        writer_action["draft_mode"] = dm.lower() in (
                            "true", "1", "yes")
                    elif "dry run" in _lower or "voice test" in _lower:
                        writer_action["draft_mode"] = True

                    # context_files: expect bracketed list
                    cf = _extract("context_files")
                    if cf and cf.startswith("[") and cf.endswith("]"):
                        inner = cf[1:-1]
                        paths = [
                            p.strip().strip('"').strip("'")
                            for p in inner.split(",")
                            if p.strip()
                        ]
                        if paths:
                            writer_action["context_files"] = paths

                    # Reasonable defaults if still unset
                    if "content_type" not in writer_action:
                        if "op-ed" in _lower or "op ed" in _lower or "oped" in _lower or "editorial" in _lower:
                            writer_action["content_type"] = "op-ed"
                        elif "dispatch" in _lower or "news item" in _lower:
                            writer_action["content_type"] = "dispatch"
                        elif "showcase" in _lower:
                            writer_action["content_type"] = "showcase"
                        elif "readme" in _lower:
                            writer_action["content_type"] = "readme"
                        elif "email" in _lower:
                            writer_action["content_type"] = "email"
                        elif "commit message" in _lower:
                            writer_action["content_type"] = "commit-message"
                        else:
                            writer_action["content_type"] = "generic"

                    # Default target_file — tmp for drafts
                    if "target_file" not in writer_action:
                        import hashlib as _hashlib
                        h = _hashlib.md5(stripped.encode()).hexdigest()[:8]
                        ext = ("md" if writer_action.get("output_format", "markdown") == "markdown"
                               else writer_action.get("output_format", "txt"))
                        writer_action["target_file"] = f"/tmp/writer_{h}.{ext}"

                    if not _has_writer_action:
                        action_plan.actions.append(writer_action)
                        _has_writer_action = True
                        action_note = "intent detected → dispatching writer"
                    else:
                        action_note = "action augmented with extracted fields"
                    print(
                        f"📝 [Loki] Writer {action_note} "
                        f"(voice={writer_action.get('voice') or 'default'}, "
                        f"content_type={writer_action.get('content_type')}, "
                        f"target_file={writer_action.get('target_file')}, "
                        f"style_guide={'yes' if writer_action.get('style_guide_path') else 'no'}, "
                        f"context_files={len(writer_action.get('context_files', []))}, "
                        f"byline={'yes' if writer_action.get('byline') else 'auto'}, "
                        f"n={writer_action.get('n_candidates', 1)}, "
                        f"draft_mode={writer_action.get('draft_mode', False)})")
                if _has_writer_action:
                    # Writer IS the right answer for this kind of task.
                    # Prevent the build-pipeline override from stomping it.
                    action_plan.run_pipeline = False
                    # Recompute _only_standalone now that we may have
                    # appended a writer action.
                    _only_standalone = all(
                        a.get("agent") in _standalone_agents
                        for a in action_plan.actions)

                # ── Plan-review gate: post-confirmation dispatch ──────────
                # The previous turn fired the gate ("Run this plan as-is,
                # amend it, or cancel?"). This turn the user replied. If
                # they confirmed (build/affirmation phrasing), run the
                # pipeline with the existing loki-owned todos as the brief —
                # at any proactivity level, since the gate already provided
                # explicit user consent. If they replied with a writer-shape
                # request (e.g. "amend it to also draft an op-ed") or the
                # message looks like a chat divergence, leave it to the
                # normal flow.
                # Use planner_wants_build (the permissive predicate — matches
                # build verbs AND bare affirmations like "yes" / "go" / "make
                # it so"). runtime_wants_build is too conservative on bare
                # affirmations because it has no prior build to anchor them
                # to — but the gate already provides that anchor (the
                # loki-owned todos), so the affirmation IS substantive in
                # this context. `_existing_loki_todos` deliberately gates
                # the post-confirm dispatch: if the user manually deleted
                # their plan via the API between turn N (gate fired) and
                # turn N+1 (this turn), an affirmation here doesn't
                # auto-launch the pipeline — there's no plan to honor. The
                # flag still gets cleared below, so the next turn flows
                # normally and the LLM can decide whether to dispatch on
                # its own merits.
                _post_gate_confirm = (
                    _plan_review_active_before
                    and not getattr(action_plan, "plan_review_pending", False)
                    and not _has_writer_action
                    and _existing_loki_todos
                    and classify_intent(stripped).planner_wants_build
                )
                if _post_gate_confirm:
                    action_plan.run_pipeline = True
                    print(
                        "✅ [Loki] Plan-review confirmed — dispatching pipeline "
                        f"with {len(_existing_loki_todos)} todo(s) as brief."
                    )
                # focus_018 inc.2 — chat-first proactivity baseline.
                # Level 0 (silent): never auto-override; Loki's reply is final.
                # Level 1 (chat):   respect Loki's decision. No keyword override.
                # Level 2 (active): keyword-driven auto-pipeline kicks in.
                # Level 3 (root):   aggressive overrides + standalone-only fallback.
                # Pre-focus_018 this check fired at `>= 1`, which forced the full
                # pipeline on any build-keyword prompt at the default level —
                # the opposite of the intended "chat-first with per-turn
                # spawning" design for level 1.
                proactive_override = (
                    not action_plan.run_pipeline
                    and self._proactivity >= 2
                    and (_has_build_kw or _has_confirmation)
                    # Plan-review gate authority: when the planner has
                    # decided this turn is a confirmation prompt (existing
                    # loki-owned todos + build affirmation), the build-keyword
                    # override MUST NOT re-trigger the dispatch. The user
                    # gets to see the plan and confirm before the pipeline
                    # spins up.
                    and not getattr(action_plan, "plan_review_pending", False)
                )
                # At proactivity 3 (root), override even when Loki only dispatched
                # standalone agents — the user clearly wants a file produced.
                # At level 2, when query explicitly asks for a FILE, standalone
                # agents can't produce it so we still override.
                _file_keywords = ("pdf", "script", "app", "program", "file", "document", "report")
                _wants_file = any(kw in _lower for kw in _file_keywords)
                if proactive_override and _only_standalone and self._proactivity < 3 and not _wants_file:
                    proactive_override = False  # Level 2: respect standalone-only (unless file requested)
                if _has_writer_action:
                    # Writer is dispatched. The pipeline would produce HTML
                    # shells + code, not voiced prose. Never override.
                    proactive_override = False
                if proactive_override:
                    print(f"⬆️ [Loki] Proactivity override: detected {'build request' if _has_build_kw else 'confirmation'} → run_pipeline=true")

                # ── Discussion/question gate ──────────────────────────────
                # Vetoes a pipeline dispatch when the user's prompt is a
                # discussion/planning question. The planner LLM sometimes
                # sets run_pipeline=true on mixed-intent prompts like
                # "Let's build X. Before we start, what features should v1
                # have?" — the user is clearly deferring the build to talk
                # through scope. Run this AFTER proactive_override so the
                # keyword heuristic gets vetoed too.
                _is_discussion = classify_intent(stripped).is_discussion_question
                if _is_discussion:
                    if action_plan.run_pipeline or proactive_override:
                        print(
                            f"💬 [Loki] Discussion-gate veto: prompt is a "
                            f"question/deferral → staying in chat"
                        )
                    action_plan.run_pipeline = False
                    proactive_override = False
                    # Strip pipeline-triggering actions so the fallthrough
                    # `any(agent in architect/coder/tester/executor)` check
                    # below doesn't re-dispatch the pipeline. Writer is
                    # stripped too unless the user explicitly signalled a
                    # prose deliverable — a scope-advice question like
                    # "what's a sensible v1 scope? Two short paragraphs."
                    # is chat, not a writer brief. Before this guard, a
                    # writer dispatched on such a prompt received a
                    # summarised 50-char task ("provide a concise v1
                    # scope") with no grounding and hallucinated
                    # training-data boilerplate.
                    _stripped_agents = [
                        "architect", "coder", "tester", "executor"
                    ]
                    if not _has_writer_kw:
                        _stripped_agents.append("writer")
                    _pre_strip = len(action_plan.actions)
                    action_plan.actions = [
                        a for a in action_plan.actions
                        if a.get("agent") not in _stripped_agents
                    ]
                    if len(action_plan.actions) != _pre_strip:
                        _has_writer_action = any(
                            a.get("agent") == "writer"
                            for a in action_plan.actions)
                    _only_standalone = (
                        action_plan.actions
                        and all(a.get("agent") in _standalone_agents
                                for a in action_plan.actions)
                    )

                needs_pipeline = (
                    action_plan.run_pipeline  # Explicit pipeline request always honored
                    or proactive_override      # Build-keyword override (level-gated)
                    or (
                        not _is_discussion
                        and not _only_standalone
                        and any(a.get("agent") in ("architect", "coder", "tester", "executor", "analyst") for a in action_plan.actions)
                    )
                )

                # focus_018 inc.2 — level 0 (silent) is strict chat. Loki's
                # reply is the full turn; no pipeline, no standalone agents.
                # This is enforced here (not at the prompt-gate level) so the
                # user still sees Loki think and reply even at level 0.
                if self._proactivity == 0:
                    if needs_pipeline or action_plan.actions:
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="loki",
                            content=(
                                "Silent mode — I'll reply but won't dispatch "
                                "any agents. Raise proactivity to 1 (chat) or "
                                "higher to enable spawning."
                            ),
                        )
                    needs_pipeline = False
                    action_plan.actions = []

                _obs_record(
                    Layer.L1, EventType.USER_NEXT_ACTION,
                    session_id=session_id,
                    turn_id=task_id,
                    payload={
                        "needs_pipeline": bool(needs_pipeline),
                        "run_pipeline_planner": bool(action_plan.run_pipeline),
                        "proactive_override": bool(proactive_override),
                        "is_discussion": bool(_is_discussion),
                        "has_build_kw": bool(_has_build_kw),
                        "has_confirmation": bool(_has_confirmation),
                        "has_prior_build": bool(_has_prior_build),
                        "only_standalone": bool(_only_standalone),
                        "has_writer_action": bool(_has_writer_action),
                        "action_agents": [
                            str(a.get("agent", ""))
                            for a in (action_plan.actions or [])
                        ],
                        "reply_length": len(action_plan.reply or ""),
                        "proactivity": self._proactivity,
                    },
                )

                if needs_pipeline:
                    pipeline_query = self._resolve_pipeline_query(stripped, history)
                    # Plan-review gate (option a): when the user has just
                    # confirmed an existing chat plan, splice the loki-owned
                    # todos into the brief. The architect still sees the
                    # original ask via _resolve_pipeline_query; the appended
                    # plan list is what makes "build from the plan" land on
                    # the actually-discussed remediations instead of the
                    # bare confirmation phrase.
                    if _post_gate_confirm:
                        pipeline_query = _augment_brief_with_todos(
                            pipeline_query, _existing_loki_todos)
                    self._save_context(action_plan, stripped, action_plan.reply,
                                      session_id=session_id)

                    # Detect model preference
                    model_pref = action_plan.model_preference
                    if not model_pref:
                        if any(kw in _lower for kw in ("local llm", "local model", "run locally", "use local", "offline")):
                            model_pref = "local"
                        elif any(kw in _lower for kw in ("cloud model", "use cloud", "remote model")):
                            model_pref = "cloud"

                    # Detect coding mode
                    coding_mode = action_plan.coding_mode
                    if not coding_mode:
                        if any(kw in _lower for kw in ("diff cod", "diff-based", "diff mode", "snippet mode")):
                            coding_mode = "diff"
                        elif any(kw in _lower for kw in ("full file", "full-file", "regenerate full")):
                            coding_mode = "full"

                    # Detect target output language. Planner is primary —
                    # it reads intent in context; regex below is a belt-and-
                    # braces fallback for phrasings the planner missed.
                    language = action_plan.language
                    if not language:
                        if any(kw in _lower for kw in (
                            "in lisp", "in common lisp", "in scheme",
                            "in racket", "in clojure", "a lisp version",
                            "write lisp", "port to lisp", "output lisp",
                        )):
                            language = "lisp"

                    _obs_record(
                        Layer.L1, EventType.DISPATCHED_TASK,
                        session_id=session_id,
                        turn_id=task_id,
                        payload={
                            "pipeline_query_length": len(pipeline_query or ""),
                            "model_preference": model_pref,
                            "coding_mode": coding_mode,
                            "language": language,
                            "workspace_id": ws_id_for_task,
                            "target_files_count": len(workspace_target_files or []),
                            "slug_hint": action_plan.slug_hint,
                            "target_mode": "workspace" if ws_id_for_task else "sandbox",
                        },
                    )
                    # Launch pipeline in BACKGROUND — don't block the user
                    pipeline_gen = self._allocate_pipeline_generation(session_id)
                    asyncio.create_task(self._run_pipeline_background(
                        pipeline_query, task_id, ctx, task_start,
                        model_preference=model_pref,
                        coding_mode=coding_mode,
                        language=language,
                        workspace_id=ws_id_for_task,
                        target_files=(
                            workspace_target_files
                            if workspace_target_files else None),
                        slug_hint=action_plan.slug_hint,
                        pipeline_generation=pipeline_gen,
                    ))
                    return task_id  # Return immediately — user can keep chatting

                # Analyst fallback: if the query looks like an analysis request
                # but Loki didn't dispatch the analyst, inject it.
                #
                # Tightened 2026-04-28: dropped over-broad terms ("task",
                # "tasks", "system", "report", "load", "resource",
                # "resources") that fired on casual chat ("we have a
                # powerful git agent", "show me the upgrade documents")
                # and pulled the analyst into Gold-mode turns where the
                # user wasn't asking for observability. Skip the fallback
                # entirely at proactivity 1 (Gold/chat) so the planner LLM
                # stays in charge — the keyword scan still runs in
                # Active/Root modes where proactive observability is the
                # point.
                _analyst_keywords = ("analy", "health", "diagnos",
                                     "monitor", "metric", "observ",
                                     "cpu utili", "memory utili")
                _wants_analyst = any(kw in _lower for kw in _analyst_keywords)
                _has_analyst = any(a.get("agent") == "analyst" for a in action_plan.actions)
                if (_wants_analyst and not _has_analyst
                        and self._proactivity >= 2):
                    action_plan.actions.append({"agent": "analyst", "task": stripped})
                    print(f"🔍 [Loki] Analyst fallback: injected analyst for query: {stripped[:60]}")

                # Non-pipeline actions (researcher, analyst, triage standalone)
                # Observability: print every action the planner emitted so
                # silent no-ops and paraphrased-task-field failures are
                # visible in the log. Without this, a planner that emits
                # zero actions (reply-only) looks identical to one that
                # dispatches correctly, and a planner that summarises a
                # verbatim brief into a short description is invisible
                # until the downstream agent hallucinates.
                if action_plan.actions:
                    print(f"🎬 [Loki] planner emitted {len(action_plan.actions)} action(s) for task {task_id}:")
                    for _i, _a in enumerate(action_plan.actions):
                        _task_str = str(_a.get("task", ""))
                        _keys = sorted(k for k in _a.keys() if k != "task")
                        print(
                            f"   [{_i}] agent={_a.get('agent','?')} "
                            f"task_len={len(_task_str)} "
                            f"keys={_keys}"
                        )
                        if _task_str:
                            _preview = _task_str.replace("\n", " ")[:200]
                            print(f"       task_preview={_preview!r}")
                else:
                    print(f"🎬 [Loki] planner emitted 0 actions for task {task_id} (reply-only)")

                for action in action_plan.actions:
                    agent_name = action.get("agent", "")
                    agent_task = action.get("task", stripped)
                    agents_used.append(agent_name)

                    self._emit_to_ctx(ctx, "agent_start", agent=agent_name,
                                      content=f"{agent_name.title()} working on: {agent_task[:80]}...")
                    try:
                        result = await asyncio.to_thread(
                            self._execute_action, agent_name, agent_task, action,
                            session_id)
                        self._emit_to_ctx(ctx, "agent_message", agent=agent_name, content=result)
                        last_action_result = result
                    except Exception as e:
                        err_msg = str(e)
                        action_failures.append({"agent": agent_name, "error": err_msg})
                        self._emit_to_ctx(ctx, "error", agent=agent_name, content=err_msg)

                # Check if learner requested a pipeline dispatch (neural training)
                if (last_action_result
                        and isinstance(last_action_result, str)
                        and last_action_result.startswith("PIPELINE_DISPATCH:")):
                    pipeline_query = last_action_result.split("PIPELINE_DISPATCH:", 1)[1].split("\n")[0].strip()
                    print(f"🧠 [Loki] Learner triggered neural pipeline: {pipeline_query[:80]}...")
                    self._save_context(action_plan, stripped, action_plan.reply,
                                      session_id=session_id)
                    pipeline_gen = self._allocate_pipeline_generation(session_id)
                    asyncio.create_task(self._run_pipeline_background(
                        pipeline_query, task_id, ctx, task_start,
                        workspace_id=ws_id_for_task,
                        target_files=(
                            workspace_target_files
                            if workspace_target_files else None),
                        pipeline_generation=pipeline_gen,
                    ))
                    return task_id

                # Save context
                self._save_context(action_plan, stripped, action_plan.reply, last_action_result,
                                  session_id=session_id)

                # Honest success accounting: if any non-pipeline agent failed
                # (including a researcher fallback surfaced as RuntimeError),
                # report task_complete with success=False and attach the first
                # error so the UI can render it.
                #
                # Chat-only turns — no actions dispatched, no pipeline, no
                # failures — emit nothing. Loki's reply already landed at
                # line 3680; rendering a "✓ Task Complete" divider under
                # casual chat ("Hello, Loki.") was confusing in Gold mode
                # because it implies a task was attempted when none was.
                chat_only = (
                    not agents_used
                    and not action_failures
                )
                if chat_only:
                    self._record_task(task_id, stripped, "chat",
                                      "", task_start)
                else:
                    task_succeeded = not action_failures
                    complete_content = action_plan.reply
                    if not task_succeeded:
                        first = action_failures[0]
                        complete_content = (
                            f"{action_plan.reply}\n\n"
                            f"⚠️ {first['agent']} failed: {first['error']}"
                        )
                    self._emit_to_ctx(ctx, "task_complete", agent="system",
                                      content=complete_content,
                                      success=task_succeeded, task_id=task_id)
                    self._record_task(task_id, stripped,
                                      "complete" if task_succeeded else "failed",
                                      " → ".join(agents_used), task_start)
            except Exception as e:
                self._emit_to_ctx(ctx, "error", agent="system", content=str(e))
                self._record_task(task_id, stripped, "failed",
                                  " → ".join(agents_used), task_start)
            finally:
                # Only teardown if pipeline wasn't launched in background
                if not needs_pipeline:
                    # Persist non-pipeline events to session store too
                    if ctx.session_id and ctx.event_log:
                        try:
                            from src.memory.session_store import get_session_store
                            store = get_session_store()
                            store.append_events(ctx.session_id, ctx.event_log)
                        except Exception:
                            pass
                    self._teardown_bus(task_id, ctx)

        return task_id

    async def _run_pipeline_background(self, query: str, task_id: str,
                                       ctx: TaskContext, task_start: float,
                                       model_preference: str = None,
                                       coding_mode: str = None,
                                       language: str = None,
                                       target_mode: Optional[str] = None,
                                       target_files: Optional[List[str]] = None,
                                       workspace_id: Optional[str] = None,
                                       slug_hint: Optional[str] = None,
                                       pipeline_generation: Optional[int] = None) -> None:
        """Run the full pipeline in background. User chat stays responsive.

        target_mode / target_files carry the self-modify flag from
        run_task into the AgentState the pipeline sees. For sandbox
        runs both are None and coder behavior is unchanged.

        workspace_id binds the pipeline to a registered Workspace.
        When set, the coder writes inside an isolated git worktree on
        that workspace's checkout instead of the default sandbox
        out/{slug}/v{N}/ path.

        pipeline_generation is the monotonic stamp allocated at
        dispatch time. ``_save_pipeline_result`` uses it to skip stale
        completions when an older pipeline finishes after a newer one
        has already written. ``None`` for sessionless calls (no
        ordering to maintain)."""
        if target_mode:
            # Explicit stdout.write+flush because uvicorn's asyncio
            # event loop can swallow print() from background tasks
            # (observed during Increment 1 shakedown on 2026-04-15).
            import sys as _sys
            _sys.stdout.write(
                f"🔓 [Pipeline] _run_pipeline_background entered "
                f"task={task_id} target_mode={target_mode} "
                f"target_files={target_files}\n")
            _sys.stdout.flush()

        # Multi-page sub-project fan-out (per_concept_sub_projects §7 M1).
        # Only applies to sandbox runs — in_place / workspace modes have
        # their own file-scoping and don't produce out/<app>/... layouts.
        # Two detection paths:
        #   1. User-explicit — detect_multi_page: the prompt names
        #      out/<app>/ + a clean page list. No LLM call.
        #   2. Architect-proposed — propose_multi_page_manifest: the
        #      prompt carries multi-page intent (keyword match) but no
        #      explicit path. A bounded LLM call fills in the manifest.
        if target_mode is None and not workspace_id:
            manifest = None
            proposer_used = False
            try:
                from src.runtime.multipage import (
                    detect_multi_page,
                    has_multi_page_intent,
                    propose_multi_page_manifest,
                )
                manifest = detect_multi_page(query)
                if manifest is None and has_multi_page_intent(query):
                    try:
                        llm = self.llm_provider.get_llm(remote=True)
                    except Exception as llm_exc:
                        llm = None
                        print(
                            f"⚠️ [Pipeline] proposer LLM unavailable: "
                            f"{llm_exc}")
                    if llm is not None:
                        with call_context(
                            caller="multi_page_proposer",
                            session_id=ctx.session_id,
                            turn_id=task_id,
                            pipeline_task_id=task_id,
                        ):
                            manifest = propose_multi_page_manifest(
                                query, llm)
                        if manifest is not None:
                            proposer_used = True
            except Exception as exc:
                print(f"⚠️ [Pipeline] multi-page detect failed: {exc}")
                manifest = None
            if manifest is not None:
                source = (
                    "architect-proposed" if proposer_used
                    else "user-explicit")
                print(
                    f"📦 [Pipeline] multi-page manifest ({source}): "
                    f"app={manifest.app_slug} "
                    f"pages={manifest.page_slugs()}")
                if proposer_used:
                    # Mirror Claude Code's plan-mode signal — let the
                    # user see the proposed decomposition before the
                    # pipelines fire, so they can cancel if it's
                    # wrong. M1 doesn't wait for ack; M3's approval
                    # gate is the place to add a pause if needed.
                    self._emit_to_ctx(
                        ctx, "agent_message", agent="architect",
                        content=(
                            f"Proposing a multi-page build for "
                            f"out/{manifest.app_slug}/: "
                            f"{', '.join(manifest.page_slugs())} "
                            f"+ composition."),
                    )
                    _obs_record(
                        Layer.L1, EventType.ARCHITECT_DECOMPOSITION,
                        session_id=ctx.session_id,
                        turn_id=task_id,
                        project_slug=manifest.app_slug,
                        payload={
                            "kind": "multi_page_proposed",
                            "app_slug": manifest.app_slug,
                            "pages": manifest.page_slugs(),
                            "page_count": len(manifest.pages),
                            "scopes_populated": sum(
                                1 for p in manifest.pages if p.scope),
                        },
                        raw_ref=(
                            f"session:{ctx.session_id}"
                            if ctx.session_id else None),
                    )
                await self._run_multipage_pipeline(
                    manifest, query, task_id, ctx, task_start,
                    pipeline_generation=pipeline_generation,
                )
                return

        # Seed the per-session todo checklist with the pipeline shape
        # (L1 dispatch boundary — per_concept_sub_projects §6.5 item 3).
        # Single point of seeding for all three callers (run_task full
        # pipeline, learner neural trigger, !focus escape hatch).
        self._seed_pipeline_todos(ctx)
        status = "unknown"
        try:
            from langchain_core.messages import HumanMessage
            mem = self._get_memory()

            # Check for prior build in this session (iterative development)
            prior_source = mem.get(self._ctx_key("loki_last_source", ctx.session_id), "")
            prior_slug = mem.get(self._ctx_key("loki_last_slug", ctx.session_id), "")
            prior_filename = mem.get(self._ctx_key("loki_last_filename", ctx.session_id), "")
            prior_output = mem.get(self._ctx_key("loki_last_output_path", ctx.session_id), "")
            # Sub-project carry (routing audit §5.2): without this,
            # a second turn in the same session that doesn't re-name
            # the nested out/<app>/<sub>/… path forgets the sub_project
            # pinned on turn 1 and the coder reads from the top-level
            # layout — same class as the M3.1 basename clobber.
            prior_sub_project = mem.get(
                self._ctx_key("loki_last_sub_project", ctx.session_id), "")

            is_iterative = prior_source and len(prior_source) > 20
            # Self-modify mode always runs fresh — never treat a
            # previous sandbox run as a prior build for iterative
            # refinement, because the target_filename and task_slug
            # semantics are different (in_place uses repo paths).
            # Workspace-bound runs are also exempt: each task runs in
            # its own fresh worktree, and the prior run's sandbox
            # artifacts are irrelevant to the new workspace edit.
            if target_mode == "in_place" or workspace_id:
                is_iterative = False

            # Increment 3 / Workspaces: for in_place runs AND for
            # workspace-bound runs, open the worktree-isolated session
            # BEFORE add_task so we can pass the worktree path through
            # add_task into init_state. The worktree is the root the
            # coder reads/writes against — the main checkout of the
            # target repo is never touched.
            sm_session = None
            sm_worktree_path: Optional[str] = None
            workspace_root: Optional[str] = None
            if target_mode == "in_place" and target_files:
                from src.runtime.self_modify_session import (
                    SelfModifySession,
                )
                slug_hint = query[:40]
                sm_session = SelfModifySession(
                    task_slug=slug_hint,
                    allowlist=list(target_files),
                )
                sm_session.__enter__()
                sm_worktree_path = str(sm_session.worktree_path)
                self._emit_to_ctx(
                    ctx, "agent_message", agent="system",
                    content=(
                        f"Self-modify worktree: {sm_session.worktree_path} "
                        f"(branch {sm_session.branch_name}, "
                        f"initial SHA {sm_session.initial_sha[:9]})"),
                )
            elif workspace_id:
                from pathlib import Path
                from src.workspace.workspace_store import (
                    get_workspace_store,
                )
                from src.workspace.workspace_session import (
                    WorkspaceSession,
                )
                ws = get_workspace_store().get(workspace_id)
                if ws is None:
                    raise RuntimeError(
                        f"session is bound to workspace {workspace_id} "
                        f"but no such workspace is registered")
                slug_hint = query[:40]
                sm_session = WorkspaceSession(
                    repo_root=Path(ws.root),
                    task_slug=slug_hint,
                    allowlist=[],  # workspace mode: any file allowed
                )
                sm_session.__enter__()
                sm_worktree_path = str(sm_session.worktree_path)
                workspace_root = sm_worktree_path
                get_workspace_store().touch(workspace_id)
                self._emit_to_ctx(
                    ctx, "agent_message", agent="system",
                    content=(
                        f"Workspace '{ws.name}' → worktree "
                        f"{sm_session.worktree_path} "
                        f"(branch {sm_session.branch_name}, "
                        f"from {ws.root} @ "
                        f"{sm_session.initial_sha[:9]})"),
                )

            # Pass self-modify flags into add_task so they're in init_state
            # at graph.invoke time — Increment 1 proved that post-hoc
            # init_state[key] = val doesn't survive LangGraph's channel
            # propagation.
            # slug_hint is only meaningful for sandbox runs. In-place
            # and workspace-bound modes overwrite target_filename anyway
            # (to target_files[0]); carrying a hint there would just be
            # noise in the logs.
            effective_slug_hint = slug_hint if not (
                target_mode == "in_place" or workspace_id
            ) else None
            # Thread correlation ids through add_task so they're in
            # init_state at graph.invoke time — the Increment 1 finding
            # is that post-hoc init_state[key] = val doesn't survive
            # LangGraph channel propagation; these must be constructor
            # args on add_task. L2 nodes read them off state to stamp
            # observation records.
            _, init_state = self.add_task(
                query,
                target_mode=target_mode,
                target_files=target_files,
                self_modify_worktree=sm_worktree_path,
                workspace_id=workspace_id,
                workspace_root=workspace_root,
                slug_hint=effective_slug_hint,
                session_id=ctx.session_id,
                api_task_id=task_id,
            )

            # Only enter iterative mode if the new task is related to the prior one.
            # Compare the new LLM-generated slug with the prior slug — if they share
            # no meaningful words, this is a new task and should get its own slug/dir.
            if is_iterative and prior_slug:
                new_slug = init_state.get("task_slug", "")
                # Shared stopword + overlap check lives in
                # src.skills.slug_tokens so the likes cluster match and
                # this iterative-mode gate agree on what counts as
                # "same project" (see PR #393 + follow-up).
                if not slugs_share_tokens(prior_slug, new_slug):
                    print(f"🆕 [Pipeline] New task detected: prior={prior_slug}, new={new_slug} — skipping iterative mode")
                    is_iterative = False

            if is_iterative:
                print(f"🔄 [Pipeline] Iterative mode: reusing slug={prior_slug}, injecting {len(prior_source)} chars of prior source")
                # Routing guard (audit §5.2/§5.3): target_filename and
                # task_slug may already be pinned by add_task for reasons
                # that override session carry. Three cases:
                #   - sub-project routing pinned them from a nested path
                #   - in_place mode pinned target_filename to target_files[0]
                #   - workspace mode pinned target_filename to target_files[0]
                # In any of these, the pinned value is more specific than
                # last-turn's slug/filename — don't clobber.
                pinned_target = bool(
                    init_state.get("sub_project")
                    or init_state.get("target_mode") == "in_place"
                    or init_state.get("workspace_root")
                )
                # Reuse the prior task slug and filename so output stays in the same dir
                if prior_slug and not pinned_target:
                    init_state["task_slug"] = prior_slug
                if prior_filename and not pinned_target:
                    from pathlib import Path
                    # Check if prior extension still matches what this query should produce.
                    # e.g., prior run produced .rs but query now matches web_keywords → .html
                    prior_ext = Path(prior_filename).suffix
                    inferred_ext = self._infer_extension(query)
                    if inferred_ext != prior_ext:
                        new_filename = Path(prior_filename).stem + inferred_ext
                        print(f"🔄 [Pipeline] Extension mismatch: prior={prior_ext}, inferred={inferred_ext} — switching to {new_filename}")
                        init_state["target_filename"] = new_filename
                    else:
                        init_state["target_filename"] = prior_filename
                    task_out_dir = Path(self.out_dir) / prior_slug
                    task_out_dir.mkdir(parents=True, exist_ok=True)
                # Restore sub_project from session memory when this turn
                # didn't re-name a nested path. Mirrors the slug/filename
                # carry above so a bare "fix the typesetting" follow-up
                # lands on the same nested file as turn 1.
                if prior_sub_project and not init_state.get("sub_project"):
                    init_state["sub_project"] = prior_sub_project
                    print(
                        f"🔄 [Pipeline] Restored sub_project={prior_sub_project!r} "
                        f"from session memory")
                # Signal to coder that this is iterative refinement
                init_state["iterative_refinement"] = True
                # Continue version numbering from prior build (don't overwrite v1)
                prior_version = mem.get(self._ctx_key("loki_last_version", ctx.session_id), 0)
                if prior_version:
                    init_state["output_version"] = prior_version

            # Inject prior research context so the planner can skip re-researching.
            # Truncation may sever an `<a2a-peer source="…">…</a2a-peer>` envelope
            # mid-content (peer replies > ~770 chars). `seal_envelope_truncation`
            # re-balances the structural marker so subsequent pipeline messages
            # don't render INSIDE a still-open envelope from any parser's
            # perspective. Same fix as the other two truncation sites
            # (loki_planner.py:994, runtime_wrapper.py:3440).
            last_result = mem.get(self._ctx_key("loki_last_result", ctx.session_id), None)
            if last_result and len(last_result) > 50 and not prior_source:
                from src.api.loki_developer_adapter import seal_envelope_truncation
                research_note = (
                    "PRIOR RESEARCH (already gathered — use this, skip re-researching):\n"
                    + seal_envelope_truncation(last_result[:800])
                )
                init_state["messages"] = init_state.get("messages", []) + [HumanMessage(content=research_note)]
            if model_preference:
                init_state["model_preference"] = model_preference
                self.memory.set("task_model_preference", model_preference)
                print(f"🎯 [Pipeline] Model preference: {model_preference}")
            if coding_mode:
                init_state["coding_mode"] = coding_mode
                self.memory.set("task_coding_mode", coding_mode)
                print(f"🎯 [Pipeline] Coding mode: {coding_mode}")
            if language:
                init_state["language"] = language
                # Deliberately not persisted to self.memory: language is
                # strictly per-task (see coder.py coding-preferences read
                # site). A prior Lisp build must not silently make the
                # next task a Lisp build.
                print(f"🎯 [Pipeline] Target language: {language}")

            # Self-modify mode: emit observability event. The flag
            # itself was already set in init_state by add_task() — no
            # post-hoc mutation needed (Increment 2 learning).
            if target_mode == "in_place":
                self._emit_to_ctx(
                    ctx, "agent_message", agent="system",
                    content=(
                        f"Self-modify mode active — target_files: "
                        f"{', '.join(target_files or [])}"),
                )

            self._emit_to_ctx(ctx, "agent_start", agent="system",
                              content=f"Pipeline started: {query[:100]}")

            # The self-modify session was already opened above
            # (before add_task), so the worktree path is already in
            # init_state. No second open here — just reuse sm_session.

            # Set thread-local task_id so node overrides know which bus to use.
            # Also bind the session id for permissions (focus_017 inc.4) so
            # `_cached_session_decision` finds session-scoped 'remember'
            # decisions without an explicit argument at each call site.
            def _run_with_context():
                self._thread_task_id.value = task_id
                try:
                    from src.skills.permissions import set_thread_session
                    _ctx = self._task_contexts.get(task_id)
                    set_thread_session(_ctx.session_id if _ctx else None)
                except Exception:
                    pass
                return self.run(init_state)

            try:
                result = await asyncio.to_thread(_run_with_context)
            except BaseException:
                # Ensure session cleanup fires on pipeline crash
                if sm_session is not None:
                    try:
                        sm_session.revert()
                        sm_session.__exit__(None, None, None)
                    except Exception as _re:
                        print(f"⚠️ [SelfModify] cleanup error: {_re}")
                raise

            # Worktree session disposition: commit on tester-pass,
            # revert on tester-fail. Unified for both !self_modify (which
            # edits Loki itself under an allowlist) and workspace-bound
            # runs (which edit arbitrary codebases, tracking files via
            # state["touched_files"]).
            if sm_session is not None:
                try:
                    # Forward touched files from AgentState into the
                    # session so commit() can stage them. The coder
                    # appends each write to state["touched_files"] via
                    # _carry_preferences; result is the final state.
                    if isinstance(result, dict):
                        for _tf in (result.get("touched_files") or []):
                            sm_session.record_touched(_tf)
                    # Workspace runs with no touched files mean the
                    # coder never wrote inside the worktree (e.g. it
                    # fell through to sandbox for some reason).
                    # Treat that as a silent no-op rather than a
                    # commit failure — we skip the commit step
                    # entirely and leave the empty branch for review.
                    _can_commit = bool(
                        sm_session.touched or sm_session.allowlist)
                    if result.get("success") and _can_commit:
                        if workspace_id:
                            commit_msg = (
                                f"feat(loki): pipeline edit on "
                                f"{init_state.get('task_slug', task_id[:8])}")
                        else:
                            commit_msg = (
                                f"feat(self_modify): pipeline edit on "
                                f"{init_state.get('task_slug', task_id[:8])}")
                        new_sha = sm_session.commit(message=commit_msg)
                        label = "Workspace" if workspace_id else "Self-modify"
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="system",
                            content=(
                                f"✅ {label} committed {new_sha[:9]} "
                                f"to {sm_session.branch_name}"),
                        )
                    elif result.get("success") and not _can_commit:
                        # Nothing to commit — leave the empty branch.
                        label = "Workspace" if workspace_id else "Self-modify"
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="system",
                            content=(
                                f"ℹ️ {label}: pipeline reported "
                                f"success but no files were written "
                                f"inside the worktree — nothing to "
                                f"commit."),
                        )
                    else:
                        sm_session.revert()
                        reverted = (
                            len(sm_session.touched)
                            if sm_session.touched
                            else len(target_files or []))
                        label = "Workspace" if workspace_id else "Self-modify"
                        self._emit_to_ctx(
                            ctx, "agent_message", agent="system",
                            content=(
                                f"⚠️ {label} tester rejected — "
                                f"reverted {reverted} file(s) "
                                f"to {sm_session.initial_sha[:9]}"),
                        )
                except Exception as sm_err:
                    print(
                        f"⚠️ [Worktree] disposition failed: {sm_err}")
                    self._emit_to_ctx(
                        ctx, "error", agent="system",
                        content=f"Worktree disposition failed: {sm_err}",
                    )
                finally:
                    sm_session.__exit__(None, None, None)

            status = "complete"
            # Carry task_slug / sub_project / output_version into the
            # task_complete metadata so the UI's heart indicator knows
            # which project/version this event refers to. Design:
            # docs/design/per_version_likes.md §2.5.
            _result_slug = (result.get("task_slug")
                            if isinstance(result, dict) else None)
            _result_sub = (result.get("sub_project")
                           if isinstance(result, dict) else None)
            _result_ver = (result.get("output_version")
                           if isinstance(result, dict) else None)
            self._emit_to_ctx(ctx, "task_complete", agent="system",
                              content=result.get("output_file", ""),
                              success=result.get("success", False),
                              task_id=task_id,
                              task_slug=_result_slug,
                              sub_project=_result_sub,
                              output_version=_result_ver)
            _obs_record(
                Layer.L1, EventType.BUILD_OUTCOME,
                session_id=ctx.session_id,
                turn_id=task_id,
                project_slug=(
                    result.get("task_slug")
                    if isinstance(result, dict) else None
                ),
                payload={
                    "success": bool(
                        result.get("success", False)
                        if isinstance(result, dict) else False
                    ),
                    "duration_s": round(time.time() - task_start, 2),
                    "target_mode": target_mode or (
                        "workspace" if workspace_id else "sandbox"
                    ),
                    "workspace_id": workspace_id,
                    "output_version": (
                        result.get("output_version")
                        if isinstance(result, dict) else None
                    ),
                    "cycles": (
                        result.get("cycles")
                        if isinstance(result, dict) else None
                    ),
                    "tester_attempts": (
                        result.get("tester_attempts")
                        if isinstance(result, dict) else None
                    ),
                    "current_model": (
                        result.get("current_model", "")
                        if isinstance(result, dict) else ""
                    ),
                    "output_file": (
                        result.get("output_file", "")
                        if isinstance(result, dict) else ""
                    ),
                },
                raw_ref=(
                    f"session:{ctx.session_id}" if ctx.session_id else None
                ),
            )
            await self._save_pipeline_result(
                result, session_id=ctx.session_id,
                pipeline_generation=pipeline_generation)
            # Write reflection journal entry (post-completion, non-blocking)
            try:
                from src.reflection.journal import append_entry
                append_entry(result, duration_s=time.time() - task_start)
            except Exception as e:
                print(f"⚠️ [Reflection] Journal write failed: {e}")
        except BaseException as e:
            status = "failed"
            _exc_type = type(e).__name__
            _exc_str = str(e) or "(empty exception message)"
            _tb_tail = _tb.format_exc()[-2000:]
            print(
                f"❌ [Pipeline] task={task_id} failed with "
                f"{_exc_type}: {_exc_str}\n{_tb_tail}")
            self._emit_to_ctx(
                ctx, "error", agent="system",
                content=f"{_exc_type}: {_exc_str}",
                traceback_tail=_tb_tail,
                task_id=task_id,
            )
            # Write reflection journal entry for failures too
            try:
                from src.reflection.journal import append_entry
                append_entry({
                    "task_id": task_id,
                    "task_slug": "",
                    "user_query": query,
                    "success": False,
                    "tester_attempts": 0,
                    "cycles": 0,
                    "agent_signals": [],
                    "llm_stats": {},
                    "current_model": "",
                    "target_filename": "",
                    "output_file": "",
                }, duration_s=time.time() - task_start)
            except Exception:
                pass
            _obs_record(
                Layer.L1, EventType.BUILD_OUTCOME,
                session_id=ctx.session_id,
                turn_id=task_id,
                payload={
                    "success": False,
                    "duration_s": round(time.time() - task_start, 2),
                    "target_mode": target_mode or (
                        "workspace" if workspace_id else "sandbox"
                    ),
                    "workspace_id": workspace_id,
                    "failure_type": _exc_type,
                },
                raw_ref=(
                    f"session:{ctx.session_id}" if ctx.session_id else None
                ),
            )
        finally:
            self._record_task(task_id, query, status,
                              "loki → pipeline", task_start)
            # Per-session build-outcome ledger. Feeds Loki's planner
            # context so session recaps can't claim a build succeeded
            # when every pipeline task this session errored. Keyed by
            # session_id, capped at 50 entries.
            outcome_slug = ""
            try:
                if isinstance(result, dict):
                    outcome_slug = str(result.get("task_slug") or "")
                if not outcome_slug:
                    outcome_slug = str(
                        init_state.get("task_slug", "")
                        if isinstance(init_state, dict) else ""
                    )
            except Exception:
                outcome_slug = ""
            self._append_build_outcome(
                ctx.session_id, task_id, query, status,
                slug=outcome_slug or None)
            # Persist pipeline events to session store so they survive
            # page reloads. The UI also persists via POST /sessions/{id}/events,
            # but that only works if the browser was watching the SSE stream.
            # This server-side persistence ensures no events are lost.
            if ctx.session_id and ctx.event_log:
                try:
                    from src.memory.session_store import get_session_store
                    store = get_session_store()
                    store.append_events(ctx.session_id, ctx.event_log)
                    print(f"💾 [Pipeline] Persisted {len(ctx.event_log)} events to session {ctx.session_id}")
                except Exception as pe:
                    print(f"⚠️ [Pipeline] Failed to persist events: {pe}")
            self._teardown_bus(task_id, ctx)

    # ── Multi-page sub-project fan-out ────────────────────────────────
    #
    # per_concept_sub_projects.md §7 M1. One outer task_id + ctx drives
    # N+1 pipeline runs (one per page + one for composition). Events,
    # observations, and todos all group under the outer task so the UI
    # sees a single session-level stream.

    def _seed_multipage_todos(self, ctx: Optional[TaskContext],
                                manifest) -> None:
        """Seed the session todo list with per-page + composition entries.

        Each todo carries a `sub_project` key so transitions can find
        the right entry without depending on content-string matching.
        Tolerant of missing ctx/session (same contract as the phase-todo
        seed).
        """
        if ctx is None or not ctx.session_id:
            return
        from src.api.todo_events import write_todos
        from src.runtime.multipage import COMPOSITION_SLUG
        todos: List[Dict[str, Any]] = []
        for p in manifest.pages:
            todos.append({
                "content": f"Build page: {p.slug}",
                "active_form": f"Building page: {p.slug}",
                "status": "pending",
                "owner": "planner",
                "sub_project": p.slug,
            })
        todos.append({
            "content": "Compose shared shell",
            "active_form": "Composing shared shell",
            "status": "pending",
            "owner": "planner",
            "sub_project": COMPOSITION_SLUG,
        })
        write_todos(
            ctx.session_id, todos, owner="planner",
            emit=lambda sid, b, a, o: self._emit_todo_change(ctx, sid, b, a, o),
        )

    def _transition_multipage_todo(self, ctx: Optional[TaskContext],
                                     sub_slug: str,
                                     to_status: str) -> None:
        """Update the todo whose sub_project matches `sub_slug`."""
        if ctx is None or not ctx.session_id:
            return
        if to_status not in ("in_progress", "done", "completed"):
            return
        canonical = "done" if to_status == "completed" else to_status
        from src.memory.session_store import get_session_store
        from src.api.todo_events import write_todos
        current = get_session_store().list_todos(ctx.session_id) or []
        if not current:
            return
        updated: List[Dict[str, Any]] = []
        changed = False
        for t in current:
            new_t = dict(t)
            if new_t.get("sub_project") == sub_slug:
                if new_t.get("status") != canonical:
                    new_t["status"] = canonical
                    changed = True
            updated.append(new_t)
        if not changed:
            return
        write_todos(
            ctx.session_id, updated, owner="pa_runtime",
            emit=lambda sid, b, a, o: self._emit_todo_change(ctx, sid, b, a, o),
        )

    async def _run_multipage_pipeline(self, manifest, query: str,
                                       task_id: str,
                                       ctx: TaskContext,
                                       task_start: float,
                                       pipeline_generation: Optional[int] = None) -> None:
        """Drive N+1 pipeline runs (pages, then composition).

        Runs sequentially (design doc §7 M1 non-goal: L2 parallelism).
        Emits events + observations under the outer task_id so the UI
        sees one coherent session stream. A failed page does not abort
        the run — composition still fires so the user can inspect
        partial output.

        pipeline_generation is forwarded to ``_save_pipeline_result``
        on the final composition run so stale-completion skipping
        treats the multipage fan-out as a single dispatch.
        """
        from src.runtime.multipage import (
            build_composition_query,
            build_page_query,
            COMPOSITION_SLUG,
        )
        self._seed_multipage_todos(ctx, manifest)
        self._emit_to_ctx(
            ctx, "agent_message", agent="loki",
            content=(
                f"Multi-page build → {manifest.app_slug}: "
                f"{len(manifest.pages)} pages "
                f"({', '.join(manifest.page_slugs())}) + composition."
            ),
        )
        _obs_record(
            Layer.L1, EventType.DISPATCHED_TASK,
            session_id=ctx.session_id,
            turn_id=task_id,
            project_slug=manifest.app_slug,
            payload={
                "kind": "multi_page",
                "app_slug": manifest.app_slug,
                "pages": manifest.page_slugs(),
                "sub_project_count": len(manifest.pages) + 1,
            },
            raw_ref=(
                f"session:{ctx.session_id}" if ctx.session_id else None
            ),
        )
        status = "unknown"
        per_run: List[Dict[str, Any]] = []
        try:
            items = list(manifest.pages) + [None]  # None = composition step
            for spec in items:
                is_composition = spec is None
                sub_slug = COMPOSITION_SLUG if is_composition else spec.slug
                self._transition_multipage_todo(ctx, sub_slug, "in_progress")
                if is_composition:
                    run_query = build_composition_query(manifest)
                    target_filename = "index.html"
                else:
                    run_query = build_page_query(manifest, spec)
                    target_filename = f"{spec.slug}.html"
                self._emit_to_ctx(
                    ctx, "agent_message", agent="loki",
                    content=(
                        f"→ {'Composition' if is_composition else 'Page ' + spec.slug}: "
                        f"out/{manifest.app_slug}/{sub_slug}/v1/{target_filename}"
                    ),
                )
                # Fresh init_state per sub-project. task_slug comes from
                # extract_pinned_slug on the run_query (which names the
                # path); the overrides pin the sub-project and filename
                # for this first-time build where nothing exists on disk.
                _, init_state = self.add_task(
                    run_query,
                    slug_hint=manifest.app_slug,
                    sub_project_override=sub_slug,
                    target_filename_override=target_filename,
                    session_id=ctx.session_id,
                    api_task_id=task_id,
                )
                # Belt-and-braces: prompt text extraction should give us
                # the app slug, but force it here so a regex miss on
                # unusual phrasings can't drop the run into a different
                # project tree.
                init_state["task_slug"] = manifest.app_slug

                def _run_child(state=init_state):
                    self._thread_task_id.value = task_id
                    try:
                        from src.skills.permissions import set_thread_session
                        set_thread_session(
                            ctx.session_id if ctx else None)
                    except Exception:
                        pass
                    return self.run(state)

                # Wrap the per-sub-project dispatch in call_context so
                # provider_call rows emitted by LLMWrapper deep in the
                # pipeline auto-stamp project_slug + sub_project (#389).
                # asyncio.to_thread copies the current contextvars into
                # the worker thread, so the context is visible inside
                # self.run().
                try:
                    with call_context(
                        project_slug=manifest.app_slug,
                        sub_project=sub_slug,
                        session_id=ctx.session_id,
                        turn_id=task_id,
                        pipeline_task_id=task_id,
                    ):
                        result = await asyncio.to_thread(_run_child)
                    per_run.append(result or {})
                except Exception as exc:
                    per_run.append({
                        "success": False, "error": str(exc),
                        "sub_project": sub_slug,
                    })
                    self._emit_to_ctx(
                        ctx, "error", agent="system",
                        content=f"Sub-project {sub_slug} failed: {exc}",
                    )

                if is_composition:
                    _obs_record(
                        Layer.L2, EventType.COMPOSITION_STEP,
                        session_id=ctx.session_id,
                        turn_id=task_id,
                        project_slug=manifest.app_slug,
                        sub_project=COMPOSITION_SLUG,
                        payload={
                            "pages": manifest.page_slugs(),
                            "success": bool(
                                per_run[-1].get("success")),
                            "output_file": (
                                per_run[-1].get("output_file")
                                if isinstance(per_run[-1], dict)
                                else None),
                        },
                        raw_ref=(
                            f"session:{ctx.session_id}"
                            if ctx.session_id else None),
                    )
                self._transition_multipage_todo(ctx, sub_slug, "completed")

            all_success = bool(per_run) and all(
                r.get("success") for r in per_run)
            landing = (
                f"out/{manifest.app_slug}/composition/v1/index.html"
            )
            self._emit_to_ctx(
                ctx, "task_complete", agent="system",
                content=landing,
                success=all_success,
                task_id=task_id,
            )
            _obs_record(
                Layer.L1, EventType.BUILD_OUTCOME,
                session_id=ctx.session_id,
                turn_id=task_id,
                project_slug=manifest.app_slug,
                payload={
                    "success": all_success,
                    "duration_s": round(time.time() - task_start, 2),
                    "target_mode": "sandbox",
                    "kind": "multi_page",
                    "pages": manifest.page_slugs(),
                    "sub_project_count": len(manifest.pages) + 1,
                    "per_run_success": [
                        bool(r.get("success")) for r in per_run],
                },
                raw_ref=(
                    f"session:{ctx.session_id}"
                    if ctx.session_id else None),
            )
            status = "complete"
            # Persist session memory from the composition run so a
            # follow-up conversational turn can iterate on the site.
            if per_run:
                await self._save_pipeline_result(
                    per_run[-1], session_id=ctx.session_id,
                    pipeline_generation=pipeline_generation)
        except BaseException as e:
            status = "failed"
            _exc_type = type(e).__name__
            _exc_str = str(e) or "(empty exception message)"
            _tb_tail = _tb.format_exc()[-2000:]
            print(
                f"❌ [MultiPage] task={task_id} failed with "
                f"{_exc_type}: {_exc_str}\n{_tb_tail}")
            self._emit_to_ctx(
                ctx, "error", agent="system",
                content=f"{_exc_type}: {_exc_str}",
                traceback_tail=_tb_tail,
                task_id=task_id,
            )
            raise
        finally:
            self._record_task(task_id, query, status,
                              "loki → multipage", task_start)
            self._append_build_outcome(
                ctx.session_id, task_id, query, status,
                slug=manifest.app_slug)
            if ctx.session_id and ctx.event_log:
                try:
                    from src.memory.session_store import get_session_store
                    store = get_session_store()
                    store.append_events(ctx.session_id, ctx.event_log)
                except Exception as pe:
                    print(f"⚠️ [MultiPage] Failed to persist events: {pe}")
            self._teardown_bus(task_id, ctx)

    async def _run_pipeline(self, query: str,
                             target_mode: Optional[str] = None,
                             target_files: Optional[List[str]] = None,
                             session_id: Optional[str] = None,
                             escape_hatch: Optional[str] = None) -> str:
        """Run the full LangGraph pipeline with its own bus (for !focus).

        target_mode / target_files are passed through to the background
        pipeline so !self_modify can reuse the !focus bypass path.

        escape_hatch tags the observation stream so mining can count
        direct-to-L2 dispatches vs. Gold-mode ones — "focus" or
        "self_modify" per the two call sites, None for any non-escape
        caller. The event is still tagged L1 because it's the user's
        turn being classified (just via a different route than the
        Gold-mode planner).
        """
        task_id, init_state = self.add_task(
            query,
            target_mode=target_mode,
            target_files=target_files,
            session_id=session_id,
            api_task_id=None,  # filled in by _run_pipeline_background
        )
        ctx = self._setup_bus(task_id, session_id=session_id)
        task_start = time.time()

        # Record user message server-side (same as Loki path)
        self._emit_to_ctx(ctx, "agent_message", agent="user", content=query)
        self._emit_to_ctx(ctx, "agent_start", agent="system",
                          content=f"Pipeline started: {query[:100]}")

        if escape_hatch:
            _obs_record(
                Layer.L1, EventType.USER_UTTERANCE,
                session_id=session_id,
                turn_id=task_id,
                payload={
                    "utterance_length": len(query or ""),
                    "stripped_length": len(query or ""),
                    "proactivity": self._proactivity,
                    "escape_hatch": escape_hatch,
                },
                raw_ref=(
                    f"session:{session_id}" if session_id else None
                ),
            )
            _obs_record(
                Layer.L1, EventType.DISPATCHED_TASK,
                session_id=session_id,
                turn_id=task_id,
                payload={
                    "pipeline_query_length": len(query or ""),
                    "target_mode": target_mode or "sandbox",
                    "target_files_count": len(target_files or []),
                    "escape_hatch": escape_hatch,
                },
            )

        # Launch in background for !focus too
        pipeline_gen = self._allocate_pipeline_generation(session_id)
        asyncio.create_task(self._run_pipeline_background(
            query, task_id, ctx, task_start,
            target_mode=target_mode,
            target_files=target_files,
            pipeline_generation=pipeline_gen,
        ))

        return task_id

    async def _save_pipeline_result(
            self, result: Dict[str, Any],
            session_id: Optional[str] = None,
            pipeline_generation: Optional[int] = None) -> None:
        # Pull everything we need from `result` and disk BEFORE taking
        # the session lock — the lock is shared with run_task's
        # planner+dispatch (which can hold it across LLM rounds), so
        # the critical section must stay tiny. The on-disk source-code
        # read can be up to 50KB and lives on whatever disk the
        # output_file points at; doing it inside the lock would queue
        # every other turn for that session behind it.
        output_file = result.get("output_file", "")
        task_slug = result.get("task_slug", "")
        target_filename = result.get("target_filename", "")

        # Read actual source code from the output file for iterative context
        source_code = result.get("source_code") or ""
        if not source_code and output_file:
            try:
                from pathlib import Path
                p = Path(output_file)
                if p.exists() and p.stat().st_size < 50_000:
                    source_code = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass

        # Per-session lock makes the seven loki_last_* writes atomic
        # relative to other pipeline completions for the same session.
        # Without it, two pipelines finishing concurrently can interleave
        # writes and leave session memory in a half-N, half-N+1 state
        # (e.g. loki_last_output_path from one run, loki_last_source from
        # another). The same lock guards run_task's planner+dispatch, so
        # _load_context in the next turn also sees a consistent snapshot.
        # Callers (_run_pipeline_background, _run_multipage_pipeline) run
        # in their own asyncio.create_task and never hold this lock at
        # call time, so there's no self-deadlock.
        async with self._session_lock(session_id):
            mem = self._get_memory()
            # Stale-completion skip (per-session generation stamp).
            # Pipeline N dispatched before pipeline N+1 may finish AFTER
            # N+1 if N runs longer. Without this guard, N's completion
            # overwrites N+1's results — user sees stale state in the
            # next turn ("which file did you write?" returns the wrong
            # one). The generation is allocated at dispatch (monotonic
            # per session) and checked against last_completed here.
            # Sessionless / generation-less callers (legacy tests, ad-
            # hoc invocations) bypass the check.
            if pipeline_generation is not None and session_id:
                last_key = self._ctx_key("loki_last_completed_gen", session_id)
                last_completed = (mem.get(last_key, 0) or 0)
                if pipeline_generation < last_completed:
                    print(
                        f"🪦 [SavePipeline] session={session_id[:8]} "
                        f"skipping stale completion gen="
                        f"{pipeline_generation} < last_completed="
                        f"{last_completed}"
                    )
                    return
                mem.set(last_key, pipeline_generation)
            # Save rich context so follow-up builds can iterate on prior output
            mem.set(self._ctx_key("loki_last_result", session_id),
                    f"Pipeline completed: {output_file}, success={result.get('success', False)}")
            mem.set(self._ctx_key("loki_last_source", session_id), source_code[:8000] if source_code else "")
            mem.set(self._ctx_key("loki_last_slug", session_id), task_slug)
            mem.set(self._ctx_key("loki_last_filename", session_id), target_filename)
            mem.set(self._ctx_key("loki_last_output_path", session_id), output_file)
            mem.set(self._ctx_key("loki_last_version", session_id), result.get("output_version", 0))
            # Sub-project carry (routing audit §5.2): persist so the next
            # turn's iterative-mode block can restore it when the prompt
            # doesn't re-name the nested path.
            mem.set(self._ctx_key("loki_last_sub_project", session_id),
                    result.get("sub_project") or "")
