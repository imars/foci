"""Tests for per-skill permission matrix (focus_013 increment 4)."""
import pytest

from src.skills.permissions import (
    ALLOW, ASK, DENY,
    PermissionConfig, PermissionDenied,
    ack, consume_ack, enforce, resolve_policy,
)


def _cfg(enabled=False, policies=None):
    return PermissionConfig(enabled=enabled, policies=policies or {})


# --- flag off → no-op (the non-negotiable) ---

def test_flag_off_is_noop(monkeypatch):
    # Even for a destructive_remote action at proactivity 0 (would normally
    # deny), the enforcer returns cleanly when the matrix is disabled.
    enforce("git_skill", "commit_and_push", proactivity=0, config=_cfg(enabled=False))


# --- presets reproduce today's proactivity semantics ---

@pytest.mark.parametrize("level,expected", [
    (0, DENY),
    (1, DENY),
    (2, ASK),
    (3, ALLOW),
])
def test_preset_destructive_remote_by_level(level, expected):
    got = resolve_policy("git_skill", "commit_and_push",
                          proactivity=level, config=_cfg(enabled=True))
    assert got == expected


@pytest.mark.parametrize("level,expected", [
    (0, DENY), (1, ASK), (2, ALLOW), (3, ALLOW),
])
def test_preset_destructive_local_by_level(level, expected):
    got = resolve_policy("file_skill", "write",
                          proactivity=level, config=_cfg(enabled=True))
    assert got == expected


def test_local_read_is_always_allowed():
    for level in range(4):
        got = resolve_policy("file_skill", "read",
                              proactivity=level, config=_cfg(enabled=True))
        assert got == ALLOW


def test_unknown_action_defaults_to_allow():
    """Un-migrated skills must not be silently broken when the flag flips."""
    got = resolve_policy("some_new_skill", "do_stuff",
                          proactivity=0, config=_cfg(enabled=True))
    assert got == ALLOW


# --- explicit policies win over presets ---

def test_explicit_policy_overrides_preset():
    cfg = _cfg(enabled=True, policies={"git_skill.commit_and_push": "allow"})
    got = resolve_policy("git_skill", "commit_and_push",
                          proactivity=0, config=cfg)
    assert got == ALLOW


def test_policy_by_skill_name_only():
    cfg = _cfg(enabled=True, policies={"github_skill": "deny"})
    got = resolve_policy("github_skill", "create_issue",
                          proactivity=3, config=cfg)
    assert got == DENY


# --- enforce semantics ---

def test_enforce_deny_raises_permission_denied():
    with pytest.raises(PermissionDenied) as excinfo:
        enforce("git_skill", "commit_and_push",
                proactivity=0, config=_cfg(enabled=True))
    assert excinfo.value.skill == "git_skill"
    assert excinfo.value.action == "commit_and_push"


def test_enforce_ask_without_ack_denies():
    with pytest.raises(PermissionDenied):
        enforce("git_skill", "commit_and_push",
                proactivity=2, config=_cfg(enabled=True))


def test_enforce_ask_with_ack_allows_once():
    ack("git_skill", "commit_and_push")
    # First call consumes the ack
    enforce("git_skill", "commit_and_push",
            proactivity=2, config=_cfg(enabled=True))
    # Second call without a new ack denies
    with pytest.raises(PermissionDenied):
        enforce("git_skill", "commit_and_push",
                proactivity=2, config=_cfg(enabled=True))


def test_consume_ack_is_one_shot():
    ack("x", "y")
    assert consume_ack("x", "y") is True
    assert consume_ack("x", "y") is False  # gone after consume


# --- git_skill.commit_and_push integration ---

def test_commit_and_push_short_circuits_on_deny(monkeypatch):
    """With the matrix enabled and proactivity 0, commit_and_push must
    not touch git at all — it returns a short-circuit error string."""
    from src.skills import git_skill

    called = {"n": 0}

    def fake_commit(*a, **k):
        called["n"] += 1
        return "Committed: ..."

    monkeypatch.setattr(git_skill, "git_commit", fake_commit)

    # Force the matrix on + proactivity 0 via patched config loader,
    # and make current_proactivity() return 0 for this call.
    from src.skills import permissions as perm
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    out = git_skill.commit_and_push("test commit")
    assert "permission denied" in out.lower()
    assert called["n"] == 0  # git_commit was NEVER called


def test_commit_and_push_flag_off_proceeds(monkeypatch):
    """Flag-off is the non-negotiable default path: commit_and_push
    reaches git_commit regardless of proactivity."""
    from src.skills import git_skill
    from src.skills import permissions as perm

    called = {"n": 0}

    def fake_commit(*a, **k):
        called["n"] += 1
        return "Committed: ok"

    monkeypatch.setattr(git_skill, "git_commit", fake_commit)
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=False)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    # Neutralise the follow-on push + PR logic so we can isolate the gate.
    import types
    monkeypatch.setattr(git_skill, "normalize_repo_path", lambda *_a, **_k: None)
    # Path below tries repo.git.push — if we return "Committed" from
    # git_commit, that branch is taken. Wrap in try so the test passes
    # whether or not the push path raises; we only care that git_commit
    # was reached.
    try:
        git_skill.commit_and_push("x")
    except Exception:
        pass
    assert called["n"] == 1
