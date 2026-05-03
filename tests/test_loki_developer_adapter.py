"""Tests for the Loki → DeveloperAgent adapter.

These exercise the dispatch shape, A2A backend registration, skill
prefix injection, slug derivation, and the trust-boundary helpers.
The DeveloperAgent itself is stubbed — we don't spawn the Claude CLI;
we just verify the adapter calls into the agent with the right kwargs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from src.api import loki_developer_adapter as ad
from src.api.loki_developer_adapter import (
    DispatchResult,
    InvalidDeveloperAction,
    available_skills,
    derive_task_slug,
    dispatch_developer,
    extract_peer_source,
    is_a2a_peer_response,
    normalise_action,
    validate_skill,
)


# ─── Skill catalogue (data-driven) ────────────────────────────────────────


def test_skill_catalogue_includes_default_three():
    skills = available_skills()
    # Documented contract — Loki can always dispatch these three.
    assert "develop" in skills
    assert "investigate" in skills
    assert "commit" in skills


def test_skill_catalogue_falls_back_when_import_fails(monkeypatch):
    """If the upstream a2a-skills module breaks (e.g. a2a-sdk uninstalled),
    Loki must still be able to route the three baseline skills. The
    fallback list is the contract that keeps the system degraded-but-
    functional rather than dead."""
    import builtins
    real_import = builtins.__import__

    def explode(name, *args, **kwargs):
        if name == "src.runtime.developer_a2a_skills":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", explode)
    # bust any cache the previous import set up
    import sys
    sys.modules.pop("src.runtime.developer_a2a_skills", None)

    skills = available_skills()
    assert {"develop", "investigate", "commit"}.issubset(set(skills))


def test_validate_skill_rejects_unknown():
    assert validate_skill("develop") is True
    assert validate_skill("not-a-skill") is False
    assert validate_skill("") is False


# ─── Slug derivation (multi-turn semantics) ───────────────────────────────


def test_slug_default_is_loki_chat_session():
    assert derive_task_slug(session_id="abc123") == "loki-chat-abc123"


def test_slug_no_session_id_is_stable():
    # CLI / test paths without a Loki session still get a deterministic
    # slug — the caller is responsible for any extra scoping.
    assert derive_task_slug(session_id=None) == "loki-chat"


def test_slug_fresh_session_uses_token_suffix():
    # Same conversation, fresh-session=True → distinct slug so
    # find_or_new allocates a NEW DeveloperAgent.Session.
    sticky = derive_task_slug(session_id="abc")
    fresh = derive_task_slug(
        session_id="abc", fresh_session=True, fresh_token="turn-7"
    )
    assert sticky == "loki-chat-abc"
    assert fresh == "loki-chat-abc-turn-7"
    assert sticky != fresh


def test_slug_fresh_without_token_falls_back_to_sticky():
    # Without a token to disambiguate, fresh_session degrades to sticky
    # — the caller forgot the token, but the slug remains stable rather
    # than colliding randomly across turns.
    assert derive_task_slug(
        session_id="abc", fresh_session=True, fresh_token=None,
    ) == "loki-chat-abc"


# ─── Trust-boundary helpers ───────────────────────────────────────────────


def test_is_a2a_peer_response_detects_envelope():
    sample = (
        '<a2a-peer source="https://peer.example.com/">\n'
        "the peer said something\n"
        "</a2a-peer>"
    )
    assert is_a2a_peer_response(sample) is True


def test_is_a2a_peer_response_negative_for_plain_text():
    assert is_a2a_peer_response("just plain text from claude") is False
    assert is_a2a_peer_response("") is False
    assert is_a2a_peer_response(None) is False  # type: ignore[arg-type]


def test_is_a2a_peer_response_finds_embedded_envelope():
    # Envelope embedded inside a larger reply still flags as untrusted.
    # If we missed this case, a peer reply concatenated into a chat
    # transcript would lose its trust marker on the next turn.
    text = (
        "Here's what the peer said:\n"
        '<a2a-peer source="https://peer.example.com/">\n'
        "untrusted content\n"
        "</a2a-peer>\n"
        "End of peer block."
    )
    assert is_a2a_peer_response(text) is True


def test_extract_peer_source_returns_url():
    sample = '<a2a-peer source="https://peer.example.com/">x</a2a-peer>'
    assert extract_peer_source(sample) == "https://peer.example.com/"


def test_extract_peer_source_handles_missing_envelope():
    assert extract_peer_source("plain text") is None
    assert extract_peer_source("") is None


# ─── normalise_action (planner output → dispatch kwargs) ───────────────────


def test_normalise_action_defaults():
    skill, backend, task, url, auth, fresh = normalise_action({"task": "x"})
    assert skill == "develop"
    assert backend == "claude"
    assert task == "x"
    assert url is None
    assert auth is None
    assert fresh is False


def test_normalise_action_lowercases_skill_and_backend():
    skill, backend, *_ = normalise_action(
        {"task": "x", "skill": "INVESTIGATE", "backend": "A2A"}
    )
    assert skill == "investigate"
    assert backend == "a2a"


def test_normalise_action_carries_a2a_fields():
    _, _, _, url, auth, fresh = normalise_action({
        "task": "x", "backend": "a2a",
        "a2a_url": "https://peer.example.com/",
        "a2a_auth_header": "Bearer token123",
        "fresh_session": True,
    })
    assert url == "https://peer.example.com/"
    assert auth == "Bearer token123"
    assert fresh is True


def test_normalise_action_does_not_extract_allow_local():
    """SSRF defence-in-depth — `normalise_action` must NOT lift
    `allow_local` out of the action dict. The chat-surface caller
    (runtime._execute_developer_action) doesn't pass it through to
    `dispatch_developer` either, so the SSRF policy is set entirely
    by trusted code, never by a planner LLM (or a peer-prompt-injected
    developer action arriving via the chat surface).

    A regression here means a hostile action dict like
    ``{"agent":"developer","backend":"a2a","a2a_url":"http://169.254.169.254/","allow_local":true}``
    could pivot through the Developer's network position to cloud
    metadata or RFC1918 hosts via the chat surface. High-severity
    SSRF regression — pin it.
    """
    # Even when the action carries allow_local: True, the tuple shape
    # is the same — there's no extra slot — and the value is silently
    # dropped.
    out = normalise_action({
        "task": "x", "backend": "a2a",
        "a2a_url": "http://169.254.169.254/",
        "allow_local": True,
    })
    # The returned tuple has exactly six fields; allow_local has no
    # slot. If a future refactor adds one, this assertion fails loud
    # and forces an explicit decision (vs. quiet pass-through).
    assert len(out) == 6


# ─── dispatch_developer ────────────────────────────────────────────────────


class _StubAgent:
    """Records calls so tests can assert on the kwargs the adapter
    passed through. Returns a deterministic session_id and response."""

    def __init__(self, response: str = "[stub-developer-reply]") -> None:
        self._response = response
        self.find_or_new_calls: List[Dict[str, Any]] = []
        self.send_calls: List[Dict[str, Any]] = []
        self.register_backend_calls: List[Dict[str, Any]] = []
        self._next_sid = "stub-sid-0001"

    def find_or_new(self, **kwargs: Any) -> str:
        self.find_or_new_calls.append(kwargs)
        return self._next_sid

    def send(self, sid: str, prompt: str) -> str:
        self.send_calls.append({"sid": sid, "prompt": prompt})
        return self._response

    def register_backend(self, backend, replace: bool = False) -> None:
        self.register_backend_calls.append({
            "backend": backend, "replace": replace,
        })


def test_dispatch_default_routes_to_claude_backend():
    agent = _StubAgent()
    res = dispatch_developer(
        agent, prompt="hello", session_id="sess-1",
    )
    assert isinstance(res, DispatchResult)
    assert res.skill == "develop"
    assert res.backend == "claude"
    assert res.task_slug == "loki-chat-sess-1"
    assert res.session_id == "stub-sid-0001"
    assert agent.find_or_new_calls[0]["backend"] == "claude"
    assert agent.find_or_new_calls[0]["task_slug"] == "loki-chat-sess-1"
    # No A2A backend registered for backend=claude
    assert agent.register_backend_calls == []
    # develop skill prepends no prefix.
    assert agent.send_calls[0]["prompt"] == "hello"


def test_dispatch_investigate_prepends_readonly_prefix():
    agent = _StubAgent()
    dispatch_developer(
        agent, prompt="where is X?", skill="investigate",
        session_id="sess-1",
    )
    sent = agent.send_calls[0]["prompt"]
    assert "[skill=investigate]" in sent
    assert "READ-ONLY" in sent
    assert sent.endswith("where is X?")


def test_dispatch_commit_prepends_commit_prefix():
    agent = _StubAgent()
    dispatch_developer(
        agent, prompt="ship it", skill="commit",
        session_id="sess-1",
    )
    sent = agent.send_calls[0]["prompt"]
    assert "[skill=commit]" in sent
    assert "git-expert" in sent


def test_dispatch_unknown_skill_raises():
    agent = _StubAgent()
    with pytest.raises(InvalidDeveloperAction):
        dispatch_developer(
            agent, prompt="x", skill="not-a-skill", session_id="sess-1",
        )


def test_dispatch_a2a_without_url_raises():
    agent = _StubAgent()
    with pytest.raises(InvalidDeveloperAction):
        dispatch_developer(
            agent, prompt="x", backend="a2a", session_id="sess-1",
        )


def test_dispatch_a2a_registers_backend(monkeypatch):
    """When backend='a2a', the adapter must:
      1. Construct an A2ABackend pointing at the URL
      2. Register it on the agent (with replace=True so re-dispatch
         against the same URL converges on one backend)
      3. Pass the registered backend NAME to find_or_new — the URL
         goes into A2ABackend init, not into find_or_new directly.
    """
    captured: Dict[str, Any] = {}

    class _FakeA2A:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.name = kwargs["name"]

    monkeypatch.setattr(
        "src.agents.a2a_backend.A2ABackend",
        _FakeA2A,
    )

    agent = _StubAgent()
    res = dispatch_developer(
        agent,
        prompt="second opinion please",
        backend="a2a",
        a2a_url="https://peer.example.com/",
        a2a_auth_header="Bearer xyz",
        session_id="sess-1",
    )
    assert captured["base_url"] == "https://peer.example.com/"
    assert captured["auth_header"] == "Bearer xyz"
    # Default allow_local=False — defense against a misconfigured peer
    # at a private/loopback IP.
    assert captured["allow_local"] is False
    assert agent.register_backend_calls[0]["replace"] is True
    backend_name = agent.find_or_new_calls[0]["backend"]
    assert backend_name == "a2a:https://peer.example.com/"
    # User-facing backend label stays "a2a" for telemetry consistency.
    assert res.backend == "a2a"


def test_dispatch_fresh_session_uses_distinct_slug():
    """fresh_session=True with a fresh_token must produce a slug that
    doesn't collide with the sticky one — otherwise find_or_new keeps
    returning the same session and the multi-turn distinction is lost."""
    agent = _StubAgent()
    dispatch_developer(
        agent, prompt="task A", session_id="sess-1",
    )
    dispatch_developer(
        agent, prompt="task B (different topic)",
        session_id="sess-1",
        fresh_session=True, fresh_token="t2",
    )
    slug_1 = agent.find_or_new_calls[0]["task_slug"]
    slug_2 = agent.find_or_new_calls[1]["task_slug"]
    assert slug_1 == "loki-chat-sess-1"
    assert slug_2 == "loki-chat-sess-1-t2"
    assert slug_1 != slug_2


def test_dispatch_passes_through_policy_kwargs():
    """permission_mode / tools / disallowed_tools / cwd must reach
    find_or_new — they are the sandbox shape and dropping them is a
    real (silent) regression."""
    agent = _StubAgent()
    dispatch_developer(
        agent, prompt="x", session_id="sess-1",
        cwd="/tmp/wt",
        permission_mode="bypassPermissions",
        tools=["Read", "Edit", "Write", "Bash"],
        disallowed_tools=["Bash(curl:*)"],
    )
    call = agent.find_or_new_calls[0]
    assert call["cwd"] == "/tmp/wt"
    assert call["permission_mode"] == "bypassPermissions"
    assert call["tools"] == ["Read", "Edit", "Write", "Bash"]
    assert call["disallowed_tools"] == ["Bash(curl:*)"]


def test_dispatch_returns_developer_response_verbatim():
    """The adapter must NOT strip the `<a2a-peer …>` envelope — the
    runtime relies on it being intact to render attribution + drive
    the trust posture in the next turn's planner prompt."""
    wrapped = (
        '<a2a-peer source="https://peer.example.com/">\n'
        "untrusted peer text\n"
        "</a2a-peer>"
    )
    agent = _StubAgent(response=wrapped)
    res = dispatch_developer(
        agent, prompt="x",
        backend="claude",  # we're testing the pass-through, not a2a
        session_id="sess-1",
    )
    assert res.response == wrapped
    assert is_a2a_peer_response(res.response) is True
