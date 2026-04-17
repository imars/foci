"""Extended permission wrap coverage (focus_015 increment 2).

Each wrapped method must:
  - be byte-identical to pre-increment when the matrix flag is off
  - short-circuit cleanly (no side effect) when matrix denies
  - route the call through enforce() exactly once per invocation
"""
import pytest


def _cfg(enabled=False, policies=None):
    from src.skills.permissions import PermissionConfig
    return PermissionConfig(enabled=enabled, policies=policies or {})


# ---------- github_skill.create_issue ----------

def test_github_create_issue_denies_without_network(monkeypatch):
    """Matrix on, proactivity 0 → denied before _run_gh is touched."""
    from src.skills import github_skill, permissions as perm

    called = {"gh": 0}
    class FakeGh:
        def __init__(self):
            self._gh_available = True
        def _run_gh(self, args):
            called["gh"] += 1
            return {"ok": True, "stdout": "http://x/issues/1"}

    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    out = github_skill.GitHubSkill.create_issue(
        FakeGh(), title="t", body="b")
    assert out["ok"] is False
    assert "permission denied" in out["error"].lower()
    assert called["gh"] == 0


def test_github_create_issue_flag_off_reaches_gh(monkeypatch):
    from src.skills import github_skill, permissions as perm

    called = {"gh": 0}
    class FakeGh:
        def __init__(self):
            self._gh_available = True
        def _run_gh(self, args):
            called["gh"] += 1
            return {"ok": True, "stdout": "https://github.com/x/y/issues/9"}

    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=False)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    out = github_skill.GitHubSkill.create_issue(
        FakeGh(), title="t", body="b")
    assert called["gh"] == 1
    assert out["ok"] is True


# ---------- github_skill.create_pr ----------

def test_github_create_pr_short_circuits_on_deny(monkeypatch):
    from src.skills import github_skill, permissions as perm

    called = {"gh": 0}
    class FakeGh:
        def __init__(self):
            self._gh_available = True
        def _run_gh(self, args):
            called["gh"] += 1
            return {"ok": True, "stdout": "http://x/pull/1"}

    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    out = github_skill.GitHubSkill.create_pr(
        FakeGh(), title="t", body="b", head="feat/x")
    assert out["ok"] is False
    assert called["gh"] == 0


# ---------- email_skill.send ----------

def test_email_send_short_circuits_on_deny(monkeypatch):
    from src.skills import email_skill, permissions as perm

    called = {"smtp": 0}

    class FakeEmailSkill(email_skill.EmailSkill):
        def __init__(self):
            # bypass real config
            self.config = {"provider": "smtp", "user": "x@y.z",
                           "imap_host": "", "smtp_host": ""}
        def _send_smtp(self, msg, to_list):
            called["smtp"] += 1
            return {"ok": True, "message_id": "<mid>"}
        def _build_attachment(self, path):
            return None

    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    skill = FakeEmailSkill()
    out = skill.send(to="a@b.co", subject="s", body="b")
    assert out["ok"] is False
    assert called["smtp"] == 0


# ---------- file_skill.write_file ----------

def test_file_write_inside_out_is_never_gated(monkeypatch, tmp_path):
    """Writes under out/ are always allowed regardless of the matrix —
    that's the expected coder-output path."""
    from src.skills import file_skill, permissions as perm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    fs = file_skill.FileSkill()
    (tmp_path / "out").mkdir()
    result = fs.write_file("foo.txt", "hello", directory="out")
    assert result.startswith(str(tmp_path))
    assert (tmp_path / "out" / "foo.txt").read_text() == "hello"


def test_file_write_outside_out_is_denied_when_matrix_on(monkeypatch, tmp_path):
    from src.skills import file_skill, permissions as perm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    fs = file_skill.FileSkill()
    (tmp_path / "elsewhere").mkdir()
    result = fs.write_file("nope.txt", "x", directory="elsewhere")
    assert "permission denied" in result.lower()
    assert not (tmp_path / "elsewhere" / "nope.txt").exists()


def test_file_write_outside_out_passes_when_matrix_off(monkeypatch, tmp_path):
    from src.skills import file_skill, permissions as perm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=False)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    fs = file_skill.FileSkill()
    (tmp_path / "data").mkdir()
    result = fs.write_file("ok.json", "{}", directory="data")
    assert (tmp_path / "data" / "ok.json").read_text() == "{}"
    assert "permission denied" not in result.lower()


def test_file_write_outside_out_respects_ask_with_preack(monkeypatch, tmp_path):
    from src.skills import file_skill, permissions as perm

    monkeypatch.chdir(tmp_path)
    # Proactivity 1 → ASK for destructive_local; pre-ack allows once.
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 1)

    fs = file_skill.FileSkill()
    (tmp_path / "data").mkdir()

    # without ack → denied
    out = fs.write_file("a.txt", "1", directory="data")
    assert "permission denied" in out.lower()
    assert not (tmp_path / "data" / "a.txt").exists()

    # with ack → allowed once
    perm.ack("file_skill", "write")
    out = fs.write_file("a.txt", "1", directory="data")
    assert (tmp_path / "data" / "a.txt").read_text() == "1"
