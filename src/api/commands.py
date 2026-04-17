"""User-invokable slash commands (focus_014 increment 1).

Claude Code-style slash commands for Foci: curated skills exposed to the
user via the Loki UI without a full LangGraph pipeline turn. Each command
is a thin synchronous handler with declared args (JSON-schema shape) and
a short description; unknown commands 404.

The registry is process-global and additive — existing agent paths are
not touched. A command never mutates AgentState and never emits pipeline
events; the only side effect is the handler's own (skill call, spawned
background task, etc.).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class CommandSpec:
    name: str                  # e.g. "research"
    description: str           # one-line summary for the UI palette
    args_schema: Dict[str, Any]  # JSON-schema-ish: {arg: {type, required, description}}
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]

    def manifest(self) -> Dict[str, Any]:
        """Serialisable shape for GET /api/commands."""
        return {
            "name": self.name,
            "description": self.description,
            "args_schema": self.args_schema,
        }


_REGISTRY: Dict[str, CommandSpec] = {}


def register(spec: CommandSpec) -> None:
    _REGISTRY[spec.name] = spec


def list_commands() -> List[Dict[str, Any]]:
    return [s.manifest() for s in sorted(_REGISTRY.values(), key=lambda s: s.name)]


def get_command(name: str) -> Optional[CommandSpec]:
    return _REGISTRY.get(name)


def unknown_command_help(name: str) -> Dict[str, Any]:
    return {
        "error": f"Unknown command: /{name}",
        "available": [m["name"] for m in list_commands()],
    }


# --- handlers ---

def _validate_required(spec: CommandSpec, args: Dict[str, Any]) -> Optional[str]:
    for arg_name, meta in (spec.args_schema or {}).items():
        if meta.get("required") and args.get(arg_name) in (None, ""):
            return f"missing required arg: {arg_name}"
    return None


def _research(args: Dict[str, Any]) -> Dict[str, Any]:
    """Single-shot research call: skip the pipeline, call Researcher directly."""
    query = str(args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "query is required"}
    try:
        from src.agents.researcher import ResearcherAgent
        # Minimal project_context; ResearcherAgent tolerates empty dicts.
        agent = ResearcherAgent({})
        report = agent.research(query, task_id="slash-cmd",
                                 task_slug="slash-research")
    except Exception as exc:
        return {"ok": False, "error": f"researcher error: {exc}"}
    # Return a bounded summary so the UI can render it cheaply. The full
    # report is already persisted by the researcher to VectorMemory/DbSkill.
    return {
        "ok": True,
        "summary": str(report.get("summary", ""))[:1200],
        "confidence": report.get("confidence", 0),
        "key_findings": [str(f)[:200] for f in (report.get("key_findings") or [])[:10]],
    }


def _email(args: Dict[str, Any]) -> Dict[str, Any]:
    """Single-shot email send: wraps EmailSkill.send()."""
    to = args.get("to")
    subject = str(args.get("subject") or "").strip()
    body = str(args.get("body") or "").strip()
    if not to or not subject or not body:
        return {"ok": False, "error": "to, subject, and body are all required"}
    try:
        from src.skills.email_skill import get_email_skill
        skill = get_email_skill()
        result = skill.send(to=to, subject=subject, body=body)
    except Exception as exc:
        return {"ok": False, "error": f"email error: {exc}"}
    # EmailSkill.send typically returns a dict or bool — normalise.
    if isinstance(result, dict):
        return {"ok": bool(result.get("ok", True)), **result}
    return {"ok": bool(result), "result": str(result)}


def _arc_solve(args: Dict[str, Any]) -> Dict[str, Any]:
    """Kick off a single-puzzle ARC solve.

    Running the full solver synchronously would block the API thread, so
    this command resolves the puzzle id + attempts + tier, spawns the
    solve in a daemon thread, and returns an acknowledgement. Progress
    is written to disk by the existing ARC runner (unchanged).
    """
    import threading
    puzzle_id = str(args.get("id") or "").strip()
    attempts = int(args.get("attempts", 3))
    tier = str(args.get("tier", "llm")).strip()
    if not puzzle_id:
        return {"ok": False, "error": "id is required (puzzle id, index, or 'last')"}

    try:
        import importlib
        arc = importlib.import_module("arc")
        resolved = arc._resolve_puzzle(puzzle_id)
        if resolved is None:
            return {"ok": False, "error": f"could not resolve puzzle id: {puzzle_id}"}
    except Exception as exc:
        return {"ok": False, "error": f"arc module not importable: {exc}"}

    run_id = f"arc-{uuid.uuid4().hex[:8]}"

    def _run():
        try:
            arc._run_solver(ids=[resolved], attempts=attempts,
                             tier=tier, parallel=False)
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ [/arc-solve {run_id}] {exc}")

    threading.Thread(target=_run, daemon=True,
                     name=f"arc-solve-{run_id}").start()
    return {"ok": True, "run_id": run_id, "puzzle_id": resolved,
            "attempts": attempts, "tier": tier}


# --- registration ---

register(CommandSpec(
    name="research",
    description="Run a single research turn without booting the full pipeline.",
    args_schema={
        "query": {"type": "string", "required": True,
                   "description": "Topic or question to research."},
    },
    handler=_research,
))

register(CommandSpec(
    name="email",
    description="Send an email via the configured EmailSkill provider.",
    args_schema={
        "to": {"type": "string", "required": True,
                "description": "Recipient address (or list of addresses)."},
        "subject": {"type": "string", "required": True},
        "body": {"type": "string", "required": True},
    },
    handler=_email,
))

register(CommandSpec(
    name="arc-solve",
    description="Kick off an ARC puzzle solve in a background thread.",
    args_schema={
        "id": {"type": "string", "required": True,
                "description": "Puzzle id, numeric index, or 'last'."},
        "attempts": {"type": "integer", "required": False,
                      "description": "Number of solver attempts (default 3)."},
        "tier": {"type": "string", "required": False,
                  "description": "Solver tier (llm, local, etc.)"},
    },
    handler=_arc_solve,
))


def invoke(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Run the named command after validating required args.

    Raises KeyError if the command is unknown — the API layer turns this
    into a 404 with the available-commands list.
    """
    spec = get_command(name)
    if spec is None:
        raise KeyError(name)
    missing = _validate_required(spec, args or {})
    if missing:
        return {"ok": False, "error": missing}
    return spec.handler(args or {})
