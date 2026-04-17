"""Tests for focus_018 conversation-baseline proactivity routing.

Coverage map per the focus_018 spec:

  Level 0 (silent): no dispatch, no pipeline — ever. Even if Loki's
    plan says dispatch / run_pipeline, the runtime overrides.
  Level 1 (chat):   honour Loki's plan. No keyword-based overrides.
                    Pure chat ("hi") → reply only.
                    Build request → dispatch whatever Loki chose.
  Level 2 (active): keyword-based overrides kick in; Loki's
                    run_pipeline=false can still be flipped to true.
  Level 3 (root):   unchanged (standalone-agents-only gets overridden too).
"""
from __future__ import annotations

import pytest


# ---- API labels endpoint ----

def test_api_labels_payload_shape():
    """GET /api/settings/proactivity now returns a labels block."""
    from fastapi.testclient import TestClient
    from src.api import server
    # Use TestClient so we don't need the server running.
    client = TestClient(server.app)
    r = client.get("/api/settings/proactivity")
    assert r.status_code == 200
    body = r.json()
    assert "proactivity" in body
    assert "labels" in body
    labels = body["labels"]
    assert set(labels.keys()) == {0, 1, 2, 3} or set(str(k) for k in labels.keys()) == {"0", "1", "2", "3"}
    # normalise — JSON always stringifies numeric keys
    names = {int(k): v["name"] for k, v in labels.items()}
    assert names == {0: "silent", 1: "chat", 2: "active", 3: "root"}


# ---- runtime routing helpers ----

def _lower_of(text):
    return text.lower()


# The override logic lives inline in _run_user_turn. Rather than
# stand up the whole runtime for unit tests, we exercise the logic
# via the exact expression it uses.

def _would_trigger_override(plan_run_pipeline: bool, prompt: str,
                              proactivity: int) -> bool:
    """Mirror of runtime_wrapper's proactive_override resolution."""
    BUILD_KEYWORDS = (
        "build", "create", "produce", "make", "implement", "generate",
        "write", "develop", "code", "output", "pdf", "script", "app",
        "program", "file", "upgrade", "integrate", "hot-swap",
        "train model", "transformer",
    )
    CONFIRM = ("yes", "ok", "okay", "go ahead", "proceed", "sure",
                "confirm", "do it")
    lower = prompt.lower()
    has_build = any(k in lower for k in BUILD_KEYWORDS)
    has_confirm = any(k in lower for k in CONFIRM)
    return (
        not plan_run_pipeline
        and proactivity >= 2  # focus_018 inc.2 — was >= 1
        and (has_build or has_confirm)
    )


def test_level_0_never_overrides():
    """Silent mode: no keyword override regardless of prompt shape."""
    assert _would_trigger_override(False, "build me an X", 0) is False
    assert _would_trigger_override(False, "yes proceed", 0) is False


def test_level_1_does_not_auto_override_on_keywords():
    """Chat-first mode: Loki's plan.run_pipeline=False is respected.
    This is the focus_018 headline behaviour change."""
    assert _would_trigger_override(False, "build me a PDF report", 1) is False
    assert _would_trigger_override(False, "yes go ahead", 1) is False
    # And a pure-chat prompt at level 1 definitely does not override.
    assert _would_trigger_override(False, "hi there", 1) is False


def test_level_2_overrides_on_build_keyword():
    """Active mode: the original keyword-based override kicks in."""
    assert _would_trigger_override(False, "build me a PDF report", 2) is True
    assert _would_trigger_override(False, "create a script", 2) is True
    assert _would_trigger_override(False, "yes proceed", 2) is True


def test_level_3_overrides_on_build_keyword():
    """Root mode: override behaviour preserved."""
    assert _would_trigger_override(False, "make me an app", 3) is True


def test_override_respects_explicit_loki_pipeline_request_at_all_levels():
    """When Loki's plan already says run_pipeline=True, the override
    branch never applies (Loki is already the source of truth)."""
    for level in range(4):
        assert _would_trigger_override(True, "build me an X", level) is False


def test_chat_only_prompts_never_override():
    """Prompts with no build/confirm keywords never trigger override."""
    for level in range(4):
        assert _would_trigger_override(False, "how are you today", level) is False


# ---- Migration contract for existing callers ----

def test_migration_contract_level_1_pre_018_maps_to_level_2_post_018():
    """The spec promise: users who relied on level-1 auto-pipeline
    can migrate by bumping to level 2. Prove the behaviours are
    equivalent at level 2 post-018 for the relevant prompts."""
    prompts = [
        "build me a PDF", "create a script", "make a new app",
        "implement a feature", "yes proceed", "ok go ahead",
    ]
    for p in prompts:
        # Level 2 post-018 still overrides on these.
        assert _would_trigger_override(False, p, 2) is True, p


def test_migration_contract_level_1_post_018_is_truly_chat_first():
    """The spec promise: post-018, level 1 never forces the pipeline
    on build keywords. Loki's plan is the only gate."""
    prompts = [
        "build me a PDF", "make a new app", "yes proceed",
        "implement a feature",
    ]
    for p in prompts:
        assert _would_trigger_override(False, p, 1) is False, p
