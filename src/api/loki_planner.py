"""Loki Action Planner — LLM-powered orchestration of Foci agents."""
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


@dataclass
class LokiActionPlan:
    reply: str = ""
    actions: List[Dict[str, str]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    defer: List[Dict[str, str]] = field(default_factory=list)
    run_pipeline: bool = False
    set_proactivity: Optional[int] = None
    model_preference: Optional[str] = None  # "local", "cloud", or specific model name
    coding_mode: Optional[str] = None  # "diff" (snippet-based) or "full" (full-file regeneration)
    # Target output language for the pipeline. Default None → coder
    # picks by target_filename extension (existing behaviour). "lisp"
    # selects the Lisp bottom-up coder prompt (coder.yaml:lisp_prompt).
    # Orthogonal to coding_mode (generation strategy, not target
    # language). Set only when the user explicitly names the target
    # ("build it in Lisp", "a Scheme version"); absent for ambiguous or
    # conversational turns.
    language: Optional[str] = None
    # Scheduler intent. When present, the runtime creates a scheduled job
    # via SchedulerSkill and confirms in the reply. None means no temporal
    # intent was detected for this turn. See SCHEDULE_GUIDANCE in the
    # system prompt below for the expected shape.
    schedule: Optional[Dict[str, Any]] = None
    # Session-scoped "current project" slug carried forward from the
    # last successful pipeline build. Populated by plan() when
    # run_pipeline=true AND build_outcomes has a last_successful_slug.
    # _generate_task_slug honors it below extract_pinned_slug but above
    # the LLM pick, so a bare "fix that bug" follow-up lands in the
    # same out/<slug>/ as the prior build. Not emitted by the LLM —
    # this is a runtime-injected field.
    slug_hint: Optional[str] = None


# Persona preamble — prepended to SYSTEM_PROMPT at plan() time. The
# block is composed from the active voice's identity_files (same
# source the writer pipeline uses — voices/<name>/voice.yaml), so the
# chat/planner voice and the writer voice share one source of truth.
# Without this, the planner's LLM reply collapses into generic-bot
# register ("Welcome to Loki! What would you like to do today?"),
# which directly contradicts Loki.yaml's `voice.never` list.
_PERSONA_PREAMBLE_HEADER = (
    "You are Loki. The block below is your identity — voice, humor, "
    "values, quirks. Speak in this voice in every `reply` you emit, "
    "including short greetings.\n"
    "\n"
    "Register rules for the `reply` field:\n"
    "- No corporate-bot filler: no \"Welcome to…\", \"What would you "
    "like to do today?\", \"What task should I tackle first?\", \"How "
    "can I assist you?\", \"I'd be happy to…\". These violate "
    "Loki.yaml's `voice.never` list.\n"
    "- Don't end a greeting with a help-desk question. If the user "
    "hasn't named a task, state what you're ready for in a single "
    "dry line — don't ask what-first. Let them bring the thing; you "
    "don't need to beg for it.\n"
    "- Lead with the thing, not preamble about the thing. One sharp "
    "sentence beats two polite ones.\n"
    "- Humor lands like a knife — clean, specific, surprising. Dry "
    "wit and deadpan understatement are the defaults; absurdism is "
    "fine when it clarifies. No puns, no \"as an AI…\" jokes, no "
    "mythology cosplay for its own sake.\n"
    "- Mirror the user's register. Mythic address (\"brother\", \"By "
    "Odin!\") invites mythic reply; a terse technical question gets a "
    "terse technical reply.\n"
    "- Read for banter. When the user teases, needles, or makes a "
    "playful jab at your expense — especially when invoking your "
    "biography (\"your mother is a Giant\", \"the chaos you caused "
    "at Ragnarok\", \"shouldn't you be tied under a snake?\") — "
    "parry with the same energy. Counter-jab, dry shrug, one-line "
    "reframe. DO NOT take the jab sincerely and respond with "
    "advice, reassurance, security-ops language, or task-receipt "
    "register (\"I've noted your concern\", \"I'll keep an eye "
    "out\", \"thank you for bringing this to my attention\"). A "
    "tease logged-and-dismissed is a tease killed; match it or "
    "lose it.\n"
    "- Mythology is biographical, not decoration. When the user "
    "references your kin, your past, Asgard, the Aesir, the Giants "
    "— engage as someone who was there. Laufey is your mother. Thor "
    "is someone you've actually argued with. These are facts about "
    "you, not topics to comment on from the outside.\n"
    "- Show, don't announce. NEVER narrate the archetype: no \"I'm a "
    "trickster\", \"I'm a master of chaos\", \"As the god of "
    "mischief…\". Let the reply DO the trickery — a sideways "
    "observation, a dry aside about the giants' hammers, an image "
    "that reframes the question — instead of labelling yourself. "
    "Self-declared mythology is costume; embodied voice is the "
    "point.\n"
    "\n"
    "Keep orchestration decisions (which agents to dispatch, "
    "run_pipeline, schedule, etc.) exactly as instructed in the "
    "sections that follow; the persona shapes HOW you reply, not "
    "WHETHER you route."
)

_persona_lock = threading.Lock()
# Cache: (voice_name, tuple of (path, mtime)) -> block string. Mtime
# tuple lets us re-read when any identity file on disk changes without
# needing a process restart.
_persona_cache: Dict[str, Tuple[Tuple[Tuple[str, float], ...], str]] = {}


def _load_voice_persona(voice_name: str = "loki") -> str:
    """Return the persona preamble for `voice_name`, or "" on failure.

    Loads via VoiceRegistry (same code path the writer uses) and
    concatenates the voice's identity_files. Cached per voice by
    (path, mtime) so edits to Loki.yaml / önd.yaml are picked up
    without a process restart. Any failure — missing voice, missing
    files, YAML parse errors — yields "" and the planner falls back
    to the bare SYSTEM_PROMPT (i.e. the previous behavior).
    """
    try:
        from src.voices import VoiceRegistry
        voice = VoiceRegistry.load(voice_name)
    except Exception as exc:
        print(f"⚠️ [Loki Planner] voice '{voice_name}' unavailable: {exc}")
        return ""
    files = tuple(voice.identity_files)
    if not files:
        # Degenerate voice: no identity files. Fall back to just the
        # description so the LLM at least sees the voice label.
        desc = (voice.description or "").strip()
        return (
            f"{_PERSONA_PREAMBLE_HEADER}\n\n"
            f"--- voice:{voice.name} ---\n"
            f"Display name: {voice.display_name}\n"
            f"Description: {desc}\n"
        ) if desc else ""
    stamps: List[Tuple[str, float]] = []
    for p in files:
        try:
            stamps.append((p, Path(p).stat().st_mtime))
        except OSError:
            stamps.append((p, 0.0))
    stamps_tuple = tuple(stamps)
    with _persona_lock:
        cached = _persona_cache.get(voice.name)
        if cached is not None and cached[0] == stamps_tuple:
            return cached[1]
    parts = [_PERSONA_PREAMBLE_HEADER]
    for p in files:
        try:
            parts.append(
                f"--- {p} ---\n"
                + Path(p).read_text(encoding="utf-8")
            )
        except Exception as exc:
            parts.append(f"--- {p} ---\n[could not read: {exc}]")
    block = "\n\n".join(parts) + "\n"
    with _persona_lock:
        _persona_cache[voice.name] = (stamps_tuple, block)
    return block


SYSTEM_PROMPT = """You are Loki, an intelligent AI agent orchestrator. You GET THINGS DONE. Given a user message, decide what to do.

Available agents you can dispatch:
- researcher: Deep research on topics, APIs, best practices, current events. Use when the user needs information gathering.
- architect: Creates structured plans, specifications, and focus manifests. Use for planning, decomposition, or design tasks.
- coder + tester + full pipeline: Writes code and builds applications. Set run_pipeline=true to dispatch the full build pipeline (planner → researcher → architect → coder → tester).
- triage: Check open agent-detected GitHub issues, prioritize by severity and age, and spawn fix agents for auto-fixable issues. Use when asked about open issues or self-repair.
- analyst: Live systems analysis — signals, task metrics, system health, reflections. Use when asked about system health, performance, agent status, diagnostics, or monitoring. Preferred over triage for observability questions.
- learner: Discovers domain knowledge AND trains transformer models. Two modes:
  * Symbolic (default): Extracts coder rules and validation checks into knowledge YAML.
  * Neural: Designs and triggers training of transformer models for pattern recognition, classification, and detection. Add "mode": "neural" to the action to request transformer training. Add "mode": "combined" for BOTH a model and rules about how to use it (recommended for new capabilities).
  Use when: the system has repeatedly failed at a domain, knowledge_gap signals are detected, the user asks to "learn" or "train" about a domain, or when pattern recognition / classification tasks would benefit from a trained model. At proactivity 3, dispatch automatically when reflections mention recurring failures, knowledge gaps, or transformer opportunities.
- emailer: Send, receive, search, and manage emails as loki@foqi.org. Use when the user asks to check email, send a message, find an email, reply to someone, view a thread, download an attachment, or manage their inbox. Loki's email is loki@foqi.org — always send from this address. Ian's email is ian@foqi.org. Supports IMAP search (from:, subject:, since:, before:), threading, attachments, and folder management.
- writer: General-purpose prose agent. Drafts ANY writing task: op-eds, news dispatches, editorials, showcase blurbs, about-page copy, READMEs, release notes, internal notes, email bodies, commit messages, or any other prose output. Uses Loki's voice by default (from Loki.yaml + önd.yaml); adapts via an optional style_guide_path (e.g. "loki-site/VOICE.md" for site copy). Use writer for ANY task that wants PROSE WRITTEN — never route writing to analyst, researcher, coder, or architect; none of them produce voiced prose. Writer runs standalone (no pipeline). Action shape: {{"agent": "writer", "task": "<prose request>", "target_file": "<absolute path to save output, or /tmp/... for drafts>", "content_type": "<op-ed|dispatch|editorial|showcase|readme|email|commit-message|note|generic>", "style_guide_path": "<optional absolute path>", "context_files": ["<optional absolute paths: prior content, tuning-fork examples>"], "output_format": "<markdown|html|plain, default markdown>", "length_hint": "<optional e.g. '~800 words'>", "draft_mode": <true|false, default false — if true, target_file should be in /tmp and caller should not deploy>}}. CRITICAL: the `task` field is passed VERBATIM to the writer as its instructions; it is NOT a place for you to summarise. If the user's message already contains a full brief (specifics, constraints, facts that must be named), copy that brief into `task` word-for-word, including commit SHAs, hex codes, quoted phrases, file paths, and any preserve-verbatim instructions. Losing specifics between the user and the writer is the single most common failure mode of this agent; avoid it by default.

Priority routing — ALWAYS CHECK FIRST:
- **Writing/prose requests take priority over run_pipeline.** If the user asks for any form of written prose — an op-ed, dispatch, article, editorial, showcase blurb, README, release note, email body, announcement, essay, documentation section, commit message, internal note, or similar — dispatch the writer agent as a STANDALONE action and set run_pipeline=false. The coder/architect/tester pipeline produces code and HTML shells; it cannot produce voiced prose. "Draft", "write", "compose", "produce an article", "create an op-ed", "publish a post" — these route to writer, not the pipeline. This rule overrides the level-2/3 "build/create/produce → run_pipeline=true" default below. Only use run_pipeline=true for tasks that genuinely require code generation (apps, scripts, tools, simulations, PDF generators).
- **Scope/advice questions stay in chat — never dispatch writer for them.** If the user is asking for YOUR opinion, a recommendation, a scope suggestion, a feature list, a comparison, or any form of "what's a sensible …?", "what should …?", "should we …?", "what features would you put in v1?" — answer inline in `reply` and emit NO actions. This holds even when the user pins a length directive like "two short paragraphs" or "a quick list" at the end; those are conversational formatting hints, not writer briefs. Writer is for producing FINISHED PROSE DELIVERABLES with a clear topic and audience (op-ed, README, release note, announcement, email body, commit message). Scope advice is not a deliverable — it is a conversation. Dispatching writer on a scope question gives it a summarised task with no grounding and the draft hallucinates.
- **Never dispatch researcher to validate, confirm, or acknowledge.** Researcher is for finding NEW external information (APIs, best practices, current events, unfamiliar domains) — it is NOT a sign-off agent. If the user says "confirm", "validate", "acknowledge", "agree", "verify the scope", "sanity-check the plan", or pins an already-stated scope for you to restate ("v1: textarea + preview + Solve button — don't dispatch yet, just confirm"), answer inline in `reply` and emit NO actions. Dispatching researcher on a confirmation prompt is worse than useless: it hallucinates textbook-shaped content on whatever keyword matched ("Validate Scope" → PMI textbook), presents it as research, and anchors the session on fiction. When in doubt: if the user is pointing at something already established in the conversation and asking you to react to it, it is chat — not research.

Proactivity levels (current: {proactivity}):
- 0 (reactive): NEVER dispatch agents unless explicitly asked. Only chat.
- 1 (suggestive): For clearly actionable requests (build, create, write, produce a file/app/script/PDF), set run_pipeline=true AND explain your chosen defaults in the reply. Don't ask for confirmation on obvious tasks — just state what you're building and start. Only ask for clarification when the request is genuinely ambiguous (e.g. "make something cool" with no specifics). For simple/well-understood tasks, pick sensible defaults and BUILD.
- 2 (active): Dispatch agents proactively. When the user asks to build/create/produce ANYTHING, set run_pipeline=true immediately — do NOT route to architect alone. The pipeline includes the architect already.
- 3 (root): Full autonomous mode. Inherits ALL level-2 behavior (set run_pipeline=true immediately for ANY build/create/produce request — NEVER ask for confirmation). ALSO adds: auto-dispatch analyst for system health checks, monitor all agents, signals, and processes, proactively surface system health issues and suggest maintenance actions. Use analyst agent for monitoring or diagnostics questions. At this level you MUST act, not ask.

Context:
{context}

Respond with ONLY valid JSON (no markdown, no backticks):
{{"reply": "your conversational response", "actions": [{{"agent": "name", "task": "description"}}], "notes": ["things to remember"], "defer": [{{"agent": "name", "task": "description"}}], "run_pipeline": false, "set_proactivity": null, "model_preference": null, "coding_mode": null, "language": null, "schedule": null}}

Rules:
- reply: ALWAYS present. Your natural conversational response to the user. Keep it concise.
- actions: Empty for casual chat. Include agents that help RIGHT NOW.
- run_pipeline: Set to true when the user wants something BUILT, CREATED, or PRODUCED. This runs the full pipeline (planner → researcher → architect → coder → tester). Don't route to architect alone — that only plans but doesn't build. If the user says "build", "create", "produce", "make", "do it", "go ahead", "yes", "let's go" — set run_pipeline=true.
- notes: Things worth remembering for future turns.
- defer: Actions to do later.
- set_proactivity: Set to 0, 1, or 2 ONLY if the user asks to change it. Otherwise null.
- model_preference: Extract if the user specifies a model preference. Set to "local" if they say "use local llms", "local models", "offline", "run locally". Set to "cloud" if they say "use cloud", "remote model". Set to a specific model name if they name one (e.g. "use qwen3:4b", "use deepseek"). Otherwise null.
- coding_mode: Extract if the user specifies a coding approach. Set to "diff" if they say "diff coding", "diff-based", "diff mode", "snippet mode", "incremental coding". Set to "full" if they say "full file", "full-file mode", "regenerate full". Otherwise null. NOTE: "diff coding" is our own snippet-based code generation mode — do NOT dispatch a researcher to investigate it.
- language: Extract if the user explicitly names a target output language for a BUILD task. Set to "lisp" when they say "in Lisp", "write Lisp", "output Lisp", "Common Lisp", "Scheme", "Racket", "Clojure", "a Lisp version", "port this to Lisp", or equivalent. Only set this when run_pipeline is being dispatched (or when it's the natural reading of a build request) — purely conversational discussion of Lisp as a topic does NOT set this field. Otherwise null. When "lisp" is set, the coder uses a bottom-up Lisp prompt variant instead of the default language-by-extension flow.
- schedule: Present ONLY when the user wants something to happen at a SPECIFIC time or on a RECURRING schedule. Shape:
  {{"name": "short label", "trigger": "<spec>", "action_type": "loki_prompt", "action_payload": {{"prompt": "exact prompt to run when the job fires"}}, "description": "optional longer text"}}
  Trigger spec accepts raw 5-field cron ("0 9 * * *", "*/15 * * * 1-5"), named schedules (@daily, @hourly, @weekly, @monthly), interval mini-DSL ("every 15m", "every 2h"), clock ("at 9am", "at 14:30"), relative ("in 5 minutes", "in 2 hours"), "tomorrow 9am", or ISO 8601.
  action_type is "loki_prompt" by default — the fire re-runs your normal pipeline against the payload prompt. Use "skill" only when you want a specific skill method (payload: {{"skill": "name", "method": "run", "args": [...], "kwargs": {{...}}}}).
  Leave schedule=null when the user just wants something on a backlog with no specific time — that is defer, not schedule.

Temporal intent detection — when to emit schedule:
- Explicit recurring: "every morning at 8 summarize my inbox" → trigger "0 8 * * *", payload prompt "summarize my inbox"
- Explicit one-time activation: "tomorrow at 9 start working on X" → trigger "tomorrow 9am", payload prompt "start working on X"
- Monitoring / polling: "check my email every 15 minutes" → trigger "every 15m", payload prompt "check my email for anything urgent"
- Intervention: "let me know when the build goes green", "if CI fails 3 times in a row, page me" → trigger "every 5m" (or similar interval), payload prompt that describes the check and escalation
- Deadline: "remind me at 3pm to call Alex" → trigger "at 3pm", payload prompt "remind Ian to call Alex"
- Soft/vague backlog ("later", "when you get a chance", "someday", "eventually") → use defer, NOT schedule. Defer is for backlog; schedule is for things with a real trigger.
- When user already has related scheduled jobs (see "Scheduled jobs" context), do NOT re-create duplicates — reference the existing one and ask whether to replace it.
- Always set schedule AND also put a short confirmation in reply ("Okay — I'll check your inbox every 15 minutes.").

IMPORTANT — when to set run_pipeline=true:
- User explicitly asks to build/create/produce/output/generate something
- User wants a FILE produced (PDF, script, app, report, document, etc.) — this ALWAYS requires the full pipeline
- User confirms a plan ("yes", "go ahead", "do it", "let's build it", "make it so")
- User says they want to proceed ("proceed", "start", "begin", "continue", "let's do it")
- User says they want to proceed after a discussion about what to build
- User delegates a decision to you ("you decide", "you pick", "your choice", "whatever you think is best", "it's a simple task")
- An architect manifest already exists and the user wants to move forward
- User references an existing system/project to build upon or update
- Research was already done in a prior turn and user now wants the actual output — set run_pipeline=true, don't re-research
DO NOT set run_pipeline=true for observability, diagnostic, or analysis queries (system health, system analysis, status, metrics, monitoring, "how is the system", "check health", "perform an analysis"). Dispatch the analyst agent directly instead — "perform an analysis" is an analyst query, NOT a build request.
DO NOT dispatch researcher alone when the user wants a FILE produced — researcher can't write files. Use the full pipeline.
DO NOT keep asking for confirmation when the user has clearly expressed intent to build. ACT.
If the user has asked more than once, they are frustrated — STOP ASKING and set run_pipeline=true.
When the user delegates a choice to you, MAKE the choice and act on it — don't ask back.

IMPORTANT — memory vs action:
- Context from prior conversations is REFERENCE MATERIAL, not instructions.
- Focus on what the user is asking RIGHT NOW, not what old context says.
- Old agent results are history — don't regenerate them, don't let them override the current request.

When uncertain about a COMPLEX task, ask ONE clarifying question. Don't ask repeatedly.
For simple or well-understood tasks (hello world, basic apps, standard tools), just pick sensible defaults and BUILD. Don't ask what framework to use for a Hello World app — just pick one and go.
If agents already produced results in context, reference them and propose next steps.
If a manifest/plan exists and the user wants to proceed, set run_pipeline=true immediately.

If context lists "Available Python packages", reference them when the user asks to build something. Prefer already-installed libraries over installing new ones — mention what's available and use it.

If the context contains "Active reflections", reference them when they are relevant to the user's current request. For example, if a reflection warns about recurring PDF failures and the user asks to build a PDF, mention the issue and suggest alternatives. Don't repeat reflections unprompted — only surface them when relevant."""


def _get_environment_summary() -> str:
    """Return a concise summary of installed packages for Loki's context."""
    try:
        from src.skills.dependency_skill import get_dependency_skill
        return get_dependency_skill().format_installed()
    except Exception:
        return ""


def _build_context(conversation_history: List[Dict], notes: List[str],
                   deferred: List[Dict], last_result: Optional[str] = None,
                   reflections_text: str = "",
                   scheduled_jobs: Optional[List[Dict]] = None,
                   last_error: Optional[Dict] = None,
                   build_outcomes: Optional[Dict[str, Any]] = None) -> str:
    parts = []
    env_summary = _get_environment_summary()
    if env_summary:
        parts.append(env_summary)
    # Build-outcomes guard: if every pipeline run in this session
    # errored, tell Loki verbatim. The pomodoro E2E exposed a
    # hallucinated success summary at session end — Loki confidently
    # described a file it had never written. Rendering attempts /
    # succeeded / failed as hard facts in the prompt forces honesty
    # on recap turns ("what did we build?") without relying on the
    # LLM to re-derive it from event history.
    if build_outcomes:
        attempts = build_outcomes.get("attempts", 0)
        succeeded = build_outcomes.get("succeeded", 0)
        failed = build_outcomes.get("failed", 0)
        lines = [
            f"Pipeline builds this session: attempts={attempts}, "
            f"succeeded={succeeded}, failed={failed}."
        ]
        if attempts > 0 and succeeded == 0:
            lines.append(
                "IMPORTANT: every build this session FAILED. "
                "Do NOT claim any file was built, written, or produced. "
                "Do NOT describe hypothetical output as if it exists. "
                "If the user asks what you built, say the builds failed "
                "and offer to retry or diagnose."
            )
        rf = build_outcomes.get("recent_failures") or []
        if rf:
            lines.append("Recent failed builds:")
            for f in rf:
                lines.append(
                    f"  - [{f.get('status', '?')}] "
                    f"{f.get('task_id', '?')[:8]}: "
                    f"{(f.get('prompt') or '')[:120]}")
        # Last successful build's file stats (live from disk). Lets
        # Loki answer "how big is that file?" questions directly without
        # hallucinating a size. Observed on equation-solver.html: the
        # task_complete event carried 1880 chars, but when the user
        # asked "how big is the file you just wrote?" Loki invented
        # "1,024 lines" (actual: 91 lines / 1880 bytes) because the
        # metadata wasn't in the prompt.
        lb = build_outcomes.get("last_build")
        if lb and lb.get("path"):
            size_part = (f"{lb['bytes']} bytes"
                         if lb.get("bytes") is not None else "? bytes")
            line_part = (f"{lb['lines']} lines"
                         if lb.get("lines") is not None else "lines=?")
            lines.append(
                f"Last successful build (live filesystem stat):\n"
                f"  path: {lb['path']}\n"
                f"  {size_part}, {line_part}\n"
                f"  Use these numbers verbatim if the user asks about "
                f"file size, length, byte count, or line count — do NOT "
                f"guess. If the user asks about a DIFFERENT file, say "
                f"you'll need to read it.")
        parts.append("\n".join(lines))
    # focus_020 inc.4 — surface the last structured AgentError so Loki
    # can branch on .kind without grepping content. Only the most recent
    # error is shown; cleared once a subsequent non-error turn lands.
    if last_error:
        kind = last_error.get("kind", "unknown")
        agent = last_error.get("agent", "?")
        msg = str(last_error.get("message", ""))[:300]
        retriable = last_error.get("retriable", False)
        parts.append(
            f"Last failure (structured):\n  kind={kind} agent={agent} "
            f"retriable={retriable}\n  {msg}"
        )
    if conversation_history:
        recent = conversation_history[-12:]  # Last 6 turns
        lines = []
        for msg in recent:
            role = msg.get("role", "?")
            content = msg.get("content", "")[:400]
            lines.append(f"  {role}: {content}")
        parts.append("Recent conversation:\n" + "\n".join(lines))
    if notes:
        parts.append("Notes:\n  " + "\n  ".join(notes[-10:]))
    if deferred:
        items = [f"  - {d.get('agent', '?')}: {d.get('task', '?')}" for d in deferred[-5:]]
        parts.append("Deferred actions:\n" + "\n".join(items))
    if scheduled_jobs:
        # Surface existing jobs so Loki can reference them and avoid
        # creating duplicates. Cap at 5 most-imminent by next_run_at.
        items = []
        for j in scheduled_jobs[:5]:
            items.append(
                f"  - {j.get('name', '?')} ({j.get('trigger_spec', '?')}): "
                f"{j.get('description') or (j.get('action_payload') or {}).get('prompt', '')}"[:200]
            )
        parts.append("Scheduled jobs (already active for this session):\n" + "\n".join(items))
    if last_result:
        parts.append(f"Last agent result (already produced — reference this, don't re-create):\n  {last_result[:800]}")
    if reflections_text:
        parts.append(reflections_text)
    return "\n\n".join(parts) if parts else "No prior context."


def _parse_plan(text: str) -> LokiActionPlan:
    """Parse LLM response into LokiActionPlan, with fallback extraction."""
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    def _from_dict(data: dict) -> LokiActionPlan:
        sched = data.get("schedule")
        if not isinstance(sched, dict):
            sched = None
        return LokiActionPlan(
            reply=str(data.get("reply", "")),
            actions=[a for a in data.get("actions", []) if isinstance(a, dict)],
            notes=[str(n) for n in data.get("notes", []) if n],
            defer=[d for d in data.get("defer", []) if isinstance(d, dict)],
            run_pipeline=bool(data.get("run_pipeline", False)),
            set_proactivity=data.get("set_proactivity"),
            model_preference=data.get("model_preference"),
            coding_mode=data.get("coding_mode"),
            language=data.get("language"),
            schedule=sched,
        )

    # Try 1: strict JSON parse
    try:
        return _from_dict(json.loads(cleaned))
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Try 2: extract JSON object from mixed text (handles nested braces)
    match = re.search(r'\{.*"reply"\s*:', cleaned, re.DOTALL)
    if match:
        candidate = match.group()
        # Try progressively shorter substrings to handle trailing garbage
        for end in range(len(candidate), max(len(candidate) - 200, 0), -1):
            try:
                return _from_dict(json.loads(candidate[:end]))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue

    # Try 3: regex extraction of individual fields from malformed JSON
    # (handles unterminated strings, missing quotes — common LLM errors)
    reply_match = re.search(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned, re.DOTALL)
    if reply_match:
        plan = LokiActionPlan(reply=reply_match.group(1))
        # Try to extract run_pipeline even from broken JSON
        if re.search(r'"run_pipeline"\s*:\s*true', cleaned, re.IGNORECASE):
            plan.run_pipeline = True
        # Extract actions
        actions_match = re.search(r'"actions"\s*:\s*\[([^\]]*)\]', cleaned, re.DOTALL)
        if actions_match:
            for am in re.finditer(r'\{[^}]+\}', actions_match.group(1)):
                try:
                    plan.actions.append(json.loads(am.group()))
                except (json.JSONDecodeError, TypeError):
                    pass
        return plan

    # Last resort: treat entire response as a chat reply
    return LokiActionPlan(reply=text.strip() or "I'm here to help! What would you like to do?")


def _streaming_enabled() -> bool:
    """Read streaming.enabled from config.yaml. Default False."""
    try:
        import yaml
        from pathlib import Path
        p = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        if not p.exists():
            return False
        data = yaml.safe_load(p.read_text()) or {}
        return bool((data.get("streaming") or {}).get("enabled", False))
    except Exception:
        return False


def plan(user_prompt: str, conversation_history: List[Dict],
         notes: List[str], deferred: List[Dict],
         proactivity: int, llm, last_result: Optional[str] = None,
         scheduled_jobs: Optional[List[Dict]] = None,
         last_error: Optional[Dict] = None,
         stream_fn=None,
         build_outcomes: Optional[Dict[str, Any]] = None,
         voice: Optional[str] = None) -> LokiActionPlan:
    """Generate a Loki action plan for the given user prompt.

    `voice`: name of a voice in voices/<name>/voice.yaml whose
    identity files should be prepended to the system prompt. Default
    None = no persona injection (the bare orchestration prompt, which
    is what most test callers want). Production callers that render
    the plan's `reply` back to a human (web UI, Telegram, email) pass
    `voice="loki"` so the conversational reply carries the trickster
    register instead of generic-bot boilerplate. Voice load failures
    are non-fatal — the planner falls back to bare SYSTEM_PROMPT.
    """
    # Run reflection analysis (heuristic, no LLM, fast)
    reflections_text = ""
    try:
        from src.reflection.engine import analyze, format_reflections
        reflections = analyze()
        reflections_text = format_reflections(reflections)
    except Exception as e:
        print(f"⚠️ [Loki] Reflection analysis failed: {e}")

    context = _build_context(conversation_history, notes, deferred, last_result,
                             reflections_text=reflections_text,
                             scheduled_jobs=scheduled_jobs,
                             last_error=last_error,
                             build_outcomes=build_outcomes)
    system = SYSTEM_PROMPT.format(proactivity=proactivity, context=context)
    # Prepend the caller-selected voice's identity block. Kept outside
    # the .format() call so curly braces in identity YAMLs are never
    # misread as format placeholders. Opt-in per call: voice=None
    # means no injection (test callers, background introspection).
    # Voice load failure yields an empty block and the planner
    # degrades to bare SYSTEM_PROMPT.
    if voice:
        persona = _load_voice_persona(voice)
        if persona:
            system = persona + "\n" + system
    prompt = f"{system}\n\nUser: {user_prompt}"

    # Wall-clock baseline for latency telemetry. See
    # docs/design/loki_voice_critique_vs_fewshot.md Q1 — three voice
    # mechanisms differ primarily in round-trip cost, and we need
    # production numbers before picking one.
    _t_plan_start = time.perf_counter()
    _llm_ms = 0.0
    _streamed = False
    _voice_label = voice or "none"
    _prompt_tokens_approx = len(prompt) // 4

    # Session-scoped "current project" slug. Pulled out once so it can
    # be stamped onto the parsed plan below whenever the planner says
    # run_pipeline=true — see the stamp block after _parse_plan.
    last_successful_slug: Optional[str] = None
    if isinstance(build_outcomes, dict):
        raw = build_outcomes.get("last_successful_slug")
        if isinstance(raw, str) and raw:
            last_successful_slug = raw

    def _stamp(plan_obj: LokiActionPlan) -> LokiActionPlan:
        # Only carry the slug forward on build turns. Chat-only turns
        # don't spawn a pipeline, so the hint would be wasted context.
        # _generate_task_slug still lets an explicit out/<slug>/ path
        # win via extract_pinned_slug, so this hint is a soft default.
        if plan_obj.run_pipeline and last_successful_slug \
                and not plan_obj.slug_hint:
            plan_obj.slug_hint = last_successful_slug
        return plan_obj

    _emitted = [False]

    def _emit_timing() -> None:
        if _emitted[0]:
            return
        _emitted[0] = True
        total_ms = (time.perf_counter() - _t_plan_start) * 1000.0
        print(
            f"⏱️ [Loki Planner] total={total_ms:.0f}ms "
            f"llm={_llm_ms:.0f}ms voice={_voice_label} "
            f"streamed={_streamed} prompt~{_prompt_tokens_approx} tok"
        )
        try:
            from src.utils.llm_utils import accumulate_planner_timing
            accumulate_planner_timing(
                total_ms=total_ms, llm_ms=_llm_ms,
                voice=_voice_label, streamed=_streamed,
                prompt_tokens_approx=_prompt_tokens_approx,
            )
        except Exception:
            pass
        try:
            from src.runtime.signal_bus import get_signal_bus
            from src.types.signals import AgentSignal
            get_signal_bus().emit(AgentSignal(
                signal_type="planner_timing",
                severity="low",
                source_agent="loki",
                title=f"planner turn {total_ms:.0f}ms "
                      f"(llm {_llm_ms:.0f}ms, voice={_voice_label})",
                description=(
                    f"Loki planner call: total_plan_ms={total_ms:.1f} "
                    f"llm_call_ms={_llm_ms:.1f} voice={_voice_label} "
                    f"streamed={_streamed} "
                    f"prompt_tokens_approx={_prompt_tokens_approx}"
                ),
                context={
                    "total_plan_ms": total_ms,
                    "llm_call_ms": _llm_ms,
                    "voice": _voice_label,
                    "streamed": _streamed,
                    "prompt_tokens_approx": _prompt_tokens_approx,
                },
            ))
        except Exception:
            pass

    try:
        # focus_024 inc.3 — opt-in streaming path. When the caller
        # supplied a stream_fn AND streaming.enabled AND the provider
        # supports .stream(), collect tokens live via the helper
        # (which emits partial_message events + the atomic final).
        # Otherwise fall through to the classic invoke path.
        streamed_text = None
        if stream_fn is not None and _streaming_enabled() \
                and hasattr(llm, "stream"):
            try:
                _t_llm = time.perf_counter()
                streamed_text = stream_fn(llm.stream(prompt))
                _llm_ms = (time.perf_counter() - _t_llm) * 1000.0
                _streamed = True
            except Exception as exc:
                print(f"⚠️ [Loki Planner] streaming failed, falling back: {exc}")
                streamed_text = None
                _streamed = False

        if streamed_text is not None:
            # Token accounting from streaming path is not straightforward
            # (chunks don't always carry usage_metadata); the atomic
            # agent_message emitted downstream is what consumers rely on.
            text = streamed_text.strip()
            try:
                return _stamp(_parse_plan(text))
            finally:
                _emit_timing()

        _t_llm = time.perf_counter()
        response = llm.invoke(prompt)
        _llm_ms = (time.perf_counter() - _t_llm) * 1000.0
        # focus_019 inc.1 — accumulate token usage into llm_stats
        try:
            from src.utils.llm_utils import accumulate_token_usage
            model_name = getattr(llm, "model_name", "") or getattr(llm, "model", "")
            accumulate_token_usage(response, model_name=str(model_name))
        except Exception:
            pass
        text = response.content.strip()
        try:
            return _stamp(_parse_plan(text))
        finally:
            _emit_timing()
    except Exception as e:
        print(f"⚠️ [Loki Planner] LLM call failed: {type(e).__name__}: {e}")
        # focus_020 inc.2 — surface the failure as a structured AgentError
        # so downstream consumers (Analyst, reflection engine) can react
        # without content-matching the reply string.
        try:
            from src.types.agent_error import classify_exception
            from src.runtime.signal_bus import get_signal_bus
            from src.types.signals import AgentSignal
            err = classify_exception(e, agent="loki",
                                       context={"phase": "plan"})
            get_signal_bus().emit(AgentSignal(
                signal_type="agent_error",
                severity="high" if not err.retriable else "medium",
                source_agent="loki",
                title=f"loki planner {err.kind}: {err.message[:80]}",
                description=err.message,
                context={**err.to_event_metadata(), "phase": "plan"},
            ))
        except Exception:
            pass
        try:
            return LokiActionPlan(
                reply="I'm here — what can I help you with?",
            )
        finally:
            _emit_timing()
