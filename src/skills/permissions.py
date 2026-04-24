"""Per-skill permission matrix (focus_013 increment 4).

Opt-in behind `permission_matrix.enabled` in config/config.yaml. When
disabled the existing proactivity levels drive behaviour exactly as
before — agents call skills directly, no wrapper is consulted.

When enabled, every call to `enforce()` resolves a policy for
`(skill, action)` via:

    1. An explicit entry in `permission_matrix.policies` (wins),
    2. Otherwise the preset derived from the current proactivity level.

A policy is one of:

    "allow"  — proceed, audited to signal bus
    "deny"   — raise PermissionDenied; never executes the action
    "ask"    — emit `permission_ask` event; if no caller override has
               pre-acked the action this turn, treat as "deny" for
               inc.4 (a full live-ask round-trip lands in a follow-up).

The matrix is purely additive: proactivity levels map onto presets such
that the flag-on defaults reproduce today's behaviour — no user loses a
capability by flipping the flag.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import yaml


ALLOW = "allow"
DENY = "deny"
ASK = "ask"
_VALID = (ALLOW, DENY, ASK)


class PermissionDenied(Exception):
    """Raised when enforce() resolves to DENY (or unacked ASK)."""

    def __init__(self, skill: str, action: str, reason: str = ""):
        self.skill = skill
        self.action = action
        self.reason = reason
        super().__init__(
            f"permission denied: {skill}.{action}"
            + (f" — {reason}" if reason else "")
        )


# --- preset tables by proactivity level ---
# Categories:
#   destructive_local  — file overwrite, git commit of unpushed changes
#   destructive_remote — git push, PR create, issue create, email send
#   network_read       — web search, URL fetch, MCP queries
#   local_read         — file read, listing, dependency inspect
#
# Level 0 (reactive):    local_read allow, all write = deny
# Level 1 (suggestive):  local_read allow, destructive_local = ask,
#                        destructive_remote = deny
# Level 2 (active):      local + destructive_local = allow,
#                        destructive_remote = ask
# Level 3 (root):        everything allow
_PRESET_TABLE: Dict[int, Dict[str, str]] = {
    0: {"local_read": ALLOW, "network_read": ALLOW,
        "destructive_local": DENY, "destructive_remote": DENY},
    1: {"local_read": ALLOW, "network_read": ALLOW,
        "destructive_local": ASK, "destructive_remote": DENY},
    2: {"local_read": ALLOW, "network_read": ALLOW,
        "destructive_local": ALLOW, "destructive_remote": ASK},
    3: {"local_read": ALLOW, "network_read": ALLOW,
        "destructive_local": ALLOW, "destructive_remote": ALLOW},
}


# --- built-in category registry for the actions we enforce in inc.4.
# Additional actions can be added by follow-up increments without
# touching this module: callers pass a `category` to enforce() directly.
_BUILTIN_CATEGORY: Dict[str, str] = {
    "git_skill.commit_and_push": "destructive_remote",
    "git_skill.push": "destructive_remote",
    "git_skill.force_push": "destructive_remote",
    "git_skill.delete_remote_branch": "destructive_remote",
    "git_skill.delete_local_branch": "destructive_local",
    "github_skill.create_issue": "destructive_remote",
    "github_skill.create_pr": "destructive_remote",
    "github_skill.pr_submit_review": "destructive_remote",
    "github_skill.pr_add_review_comment": "destructive_remote",
    "github_skill.pr_reply_to_thread": "destructive_remote",
    "github_skill.pr_resolve_thread": "destructive_remote",
    "github_skill.pr_update": "destructive_remote",
    "github_skill.pr_request_reviewers": "destructive_remote",
    "github_skill.pr_ready_for_review": "destructive_remote",
    "github_skill.pr_mark_draft": "destructive_remote",
    "github_skill.pr_rerun_failed_checks": "destructive_remote",
    "email_skill.send": "destructive_remote",
    "git_skill.commit": "destructive_local",
    "git_skill.amend": "destructive_local",
    "git_skill.amend_pushed": "destructive_remote",
    "git_skill.rebase_onto": "destructive_local",
    "git_skill.cherry_pick": "destructive_local",
    "git_skill.revert": "destructive_local",
    "git_skill.stash_drop": "destructive_local",
    "git_skill.worktree_prune": "destructive_local",
    "file_skill.write": "destructive_local",
    "file_skill.read": "local_read",
    "web_search_skill.search": "network_read",
}


@dataclass
class PermissionConfig:
    enabled: bool = False
    policies: Dict[str, str] = None  # name → policy override

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "PermissionConfig":
        """Read `permission_matrix:` from config/config.yaml."""
        if path is None:
            path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
        cfg = cls(enabled=False, policies={})
        if not path.exists():
            return cfg
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except Exception:
            return cfg
        section = (data.get("permission_matrix") or {})
        cfg.enabled = bool(section.get("enabled", False))
        pols = section.get("policies") or {}
        cfg.policies = {
            str(k): str(v).lower()
            for k, v in pols.items()
            if str(v).lower() in _VALID
        }
        return cfg


# --- thread-local bypass set so callers can pre-ack an ASK for a turn ---
_ackd = threading.local()


def ack(skill: str, action: str, *, remember: bool = False,
        session_id: Optional[str] = None) -> None:
    """Record an ack for the current thread that covers (skill, action).

    The ack is cleared automatically by `consume_ack()` when enforce()
    honours it, so a single ack allows a single call — no implicit
    blanket permission.

    focus_015 inc.6: when `remember=True`, also persist the decision
    as `allow` in the current session's permission_decisions cache so
    subsequent calls bypass ASK without a new ack. Session scope means
    a different session starts fresh. `session_id` defaults to the
    current proactivity setting's session context.
    """
    acks = getattr(_ackd, "set", None)
    if acks is None:
        acks = set()
        _ackd.set = acks
    acks.add((skill, action))
    if remember:
        try:
            from src.memory.session_store import get_session_store
            store = get_session_store()
            sid = session_id or _current_session_id()
            if sid:
                store.set_permission_decision(sid, skill, action, ALLOW)
        except Exception:
            pass


def _current_session_id() -> Optional[str]:
    """Best-effort current session lookup.

    Today this is a placeholder — a true 'current session' requires
    thread-local propagation from the API layer to skill call sites,
    which lands alongside focus_017. For now we return None when we
    can't determine it, and the remember=True ack is still recorded
    as a thread-local one-shot. Callers who need persistence can pass
    session_id explicitly.
    """
    try:
        acks = getattr(_ackd, "session_id", None)
        if isinstance(acks, str) and acks:
            return acks
    except Exception:
        pass
    return None


def set_thread_session(session_id: Optional[str]) -> None:
    """Optional: set the thread's active session_id so remember=True
    persistence can find the right session without an explicit arg."""
    try:
        _ackd.session_id = session_id
    except Exception:
        pass


# focus_017 inc.1: interactive-prompt configuration. When set, ASK
# without a pre-ack or cached decision enqueues a PermissionRequest
# onto the current task's context and blocks on its Event.
_prompt_provider: Optional[Callable[[str, str, int], Optional[str]]] = None


def set_prompt_provider(provider: Optional[Callable]) -> None:
    """Install the function used to prompt the user.

    Signature:
        provider(skill: str, action: str, proactivity: int) -> 'allow' | 'deny' | None

    None means the provider timed out or couldn't decide; enforce() then
    falls back to DENY. The runtime installs this during server startup
    to wire the TaskContext permission_queue path.
    """
    global _prompt_provider
    _prompt_provider = provider


def _cached_session_decision(skill: str, action: str) -> Optional[str]:
    """Return an 'allow' or 'deny' if the current session has persisted
    one for (skill, action); None otherwise."""
    sid = _current_session_id()
    if not sid:
        return None
    try:
        from src.memory.session_store import get_session_store
        return get_session_store().get_permission_decision(sid, skill, action)
    except Exception:
        return None


def consume_ack(skill: str, action: str) -> bool:
    acks = getattr(_ackd, "set", None)
    if acks is None:
        return False
    key = (skill, action)
    if key in acks:
        acks.discard(key)
        return True
    return False


def resolve_policy(skill: str, action: str, proactivity: int,
                    config: Optional[PermissionConfig] = None,
                    category: Optional[str] = None) -> str:
    """Return the policy (allow/deny/ask) for (skill, action)."""
    cfg = config or PermissionConfig.load()
    name = f"{skill}.{action}"
    if cfg.policies and name in cfg.policies:
        return cfg.policies[name]
    if cfg.policies and skill in cfg.policies:
        return cfg.policies[skill]
    cat = category or _BUILTIN_CATEGORY.get(name)
    if cat is None:
        # Unknown action: default to ALLOW — explicit categorisation
        # happens as skills opt in. This keeps the flag-on default
        # backward compatible for callers we haven't migrated yet.
        return ALLOW
    level = max(0, min(3, int(proactivity)))
    return _PRESET_TABLE[level][cat]


def _audit(event_type: str, skill: str, action: str, policy: str,
           proactivity: int) -> None:
    try:
        from src.types.signals import AgentSignal
        from src.runtime.signal_bus import get_signal_bus
    except Exception:
        return
    sev = {"deny": "medium", "ask": "low", "allow": "low"}.get(policy, "low")
    try:
        get_signal_bus().emit(AgentSignal(
            signal_type=event_type,
            severity=sev,
            source_agent="permissions",
            title=f"{policy}: {skill}.{action}",
            description=f"proactivity={proactivity}",
            context={"skill": skill, "action": action, "policy": policy,
                     "proactivity": proactivity},
        ))
    except Exception:
        pass


def enforce(skill: str, action: str, proactivity: int,
            *, config: Optional[PermissionConfig] = None,
            category: Optional[str] = None) -> None:
    """Enforce the policy for (skill, action) at the current proactivity.

    When the matrix is disabled this is a fast no-op. When enabled and
    resolution yields DENY (or unacked ASK) a `PermissionDenied` is
    raised; the caller must surface that cleanly. ALLOW silently audits
    and returns.
    """
    cfg = config or PermissionConfig.load()
    if not cfg.enabled:
        return  # flag off → legacy proactivity path untouched

    # focus_015 inc.6: cached session-scoped DENY is final — overrides
    # even a root-level ALLOW preset. A remembered 'deny' decision must
    # not be overridden without an explicit user 'clear' action. ALLOW
    # decisions from the cache only upgrade ASK (they do not re-enable
    # a DENY that the preset itself produced).
    remembered = _cached_session_decision(skill, action)
    if remembered == DENY:
        _audit("permission_deny", skill, action, "deny(remembered)",
                proactivity)
        raise PermissionDenied(
            skill, action,
            reason="session-cached 'deny' decision")

    policy = resolve_policy(skill, action, proactivity, cfg, category)
    if policy == ALLOW:
        _audit("permission_allow", skill, action, policy, proactivity)
        return
    if policy == ASK:
        if remembered == ALLOW:
            _audit("permission_allow", skill, action, "allow(remembered)",
                    proactivity)
            return
        if consume_ack(skill, action):
            _audit("permission_allow", skill, action, "allow(acked)", proactivity)
            return
        # focus_017 inc.1: interactive prompt path. When a provider is
        # installed, ask the user (API round-trip) and honour the reply;
        # otherwise fall through to the deny-on-unacked behaviour.
        if _prompt_provider is not None:
            _audit("permission_ask", skill, action, policy, proactivity)
            try:
                reply = _prompt_provider(skill, action, proactivity)
            except Exception:
                reply = None
            if reply == ALLOW:
                _audit("permission_allow", skill, action, "allow(prompted)",
                        proactivity)
                return
            if reply == DENY:
                _audit("permission_deny", skill, action, "deny(prompted)",
                        proactivity)
                raise PermissionDenied(
                    skill, action,
                    reason="denied by user via interactive prompt")
            # None → timeout / no response → fall through to default deny.
            raise PermissionDenied(
                skill, action,
                reason="interactive prompt timed out; default deny")
        _audit("permission_ask", skill, action, policy, proactivity)
        raise PermissionDenied(skill, action, reason=(
            "ASK policy — no pre-ack present; inc.4 treats unacked asks "
            "as deny. Grant via permissions.ack(skill, action) or flip "
            "policy in config/config.yaml:permission_matrix.policies."
        ))
    # policy == DENY
    _audit("permission_deny", skill, action, policy, proactivity)
    raise PermissionDenied(skill, action,
                            reason=f"proactivity={proactivity} → {policy}")


# --- proactivity accessor ---
# Pulls from the runtime when available so callers don't need to pass it.
def current_proactivity() -> int:
    try:
        from src.memory.session_store import get_session_store
        return int(get_session_store().get_setting("proactivity", 1))
    except Exception:
        return 1
