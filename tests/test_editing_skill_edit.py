"""Tests for EditingSkill.edit_file (focus_016 inc.2)."""
import pytest


@pytest.fixture
def skill():
    from src.skills.editing_skill import EditingSkill
    return EditingSkill()


def _cfg(**k):
    from src.skills.permissions import PermissionConfig
    defaults = {"enabled": False, "policies": {}}
    defaults.update(k)
    return PermissionConfig(**defaults)


# --- happy path: single unique edit ---

def test_unique_match_is_replaced_once(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("def foo():\n    return 1\n")
    res = skill.edit_file(str(p), "return 1", "return 2")
    assert res["ok"] is True
    assert res["occurrences_replaced"] == 1
    assert res["idempotent"] is False
    assert p.read_text() == "def foo():\n    return 2\n"


# --- uniqueness enforcement ---

def test_non_unique_match_raises_without_replace_all(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("x = 1\ny = 1\n")
    from src.skills.editing_skill import EditMatchError
    with pytest.raises(EditMatchError) as exc:
        skill.edit_file(str(p), "1", "9")
    assert "appears 2 times" in str(exc.value)
    # File must be untouched
    assert p.read_text() == "x = 1\ny = 1\n"


def test_replace_all_replaces_every_occurrence(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("x = 1\ny = 1\nz = 1\n")
    res = skill.edit_file(str(p), "1", "9", replace_all=True)
    assert res["occurrences_replaced"] == 3
    assert p.read_text() == "x = 9\ny = 9\nz = 9\n"


# --- safety rails ---

def test_empty_old_string_raises(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("hello")
    from src.skills.editing_skill import EditError
    with pytest.raises(EditError):
        skill.edit_file(str(p), "", "prefix")
    assert p.read_text() == "hello"


def test_identical_strings_raise(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    from src.skills.editing_skill import EditError
    with pytest.raises(EditError):
        skill.edit_file(str(p), "x = 1", "x = 1")


def test_missing_file_raises_match_error(tmp_path, skill):
    from src.skills.editing_skill import EditMatchError
    with pytest.raises(EditMatchError):
        skill.edit_file(str(tmp_path / "no.py"), "a", "b")


def test_directory_rejected(tmp_path, skill):
    from src.skills.editing_skill import EditError
    with pytest.raises(EditError):
        skill.edit_file(str(tmp_path), "a", "b")


# --- idempotency ---

def test_idempotent_when_new_already_in_place(tmp_path, skill):
    p = tmp_path / "a.py"
    p.write_text("return 2\n")
    res = skill.edit_file(str(p), "return 1", "return 2")
    assert res["ok"] is True
    assert res["idempotent"] is True
    assert res["occurrences_replaced"] == 0
    assert p.read_text() == "return 2\n"


def test_missing_old_and_missing_new_raises(tmp_path, skill):
    """Neither the old nor the new present → legitimate miss, not
    idempotency."""
    from src.skills.editing_skill import EditMatchError
    p = tmp_path / "a.py"
    p.write_text("completely unrelated\n")
    with pytest.raises(EditMatchError):
        skill.edit_file(str(p), "return 1", "return 2")


# --- permission wiring ---

def test_permission_deny_short_circuits(tmp_path, skill, monkeypatch):
    from src.skills import permissions as perm
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=True)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    res = skill.edit_file(str(p), "x = 1", "x = 9")
    assert res["ok"] is False
    assert "permission denied" in res["reason"].lower()
    # File untouched
    assert p.read_text() == "x = 1\n"


def test_permission_flag_off_reaches_write(tmp_path, skill, monkeypatch):
    from src.skills import permissions as perm
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    monkeypatch.setattr(perm.PermissionConfig, "load",
                        classmethod(lambda cls, path=None: _cfg(enabled=False)))
    monkeypatch.setattr(perm, "current_proactivity", lambda: 0)

    res = skill.edit_file(str(p), "x = 1", "x = 9")
    assert res["ok"] is True
    assert p.read_text() == "x = 9\n"
