"""Tests for PARuntime._learn_extension persistence-gating.

Background: PR #412 review flagged that the historical ``_learn_extension``
would write LLM-inferred extension keywords to pa_runtime.yaml, turning
an upstream hallucination (e.g. ``.lisp`` from a parenthesised arithmetic
prompt) into a cached rule that would re-trigger silently on future runs.
The fix disables on-disk persistence until proper session-success +
tester-validation gating exists; the yaml is hand-curated.

These tests lock in the no-persistence contract.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.runtime.pa_runtime import PARuntime, BOOTSTRAP_PATH


@pytest.fixture
def runtime_instance() -> PARuntime:
    """Bare PARuntime — we only call _learn_extension, no graph."""
    return PARuntime.__new__(PARuntime)


def _read_yaml_bytes() -> bytes:
    return Path(BOOTSTRAP_PATH).read_bytes()


def test_learn_extension_never_writes_yaml_for_source_extension(runtime_instance):
    """A source extension is accepted but NOT written to disk."""
    before = _read_yaml_bytes()
    # .elm is in _SOURCE_CODE_EXTENSIONS but not curated in pa_runtime.yaml
    # under lang_extensions — the historical code path would have persisted
    # it. Persistence is now disabled.
    runtime_instance._learn_extension(
        ".elm",
        "write an elm program that greets the user",
    )
    after = _read_yaml_bytes()
    assert before == after, "pa_runtime.yaml must not be mutated"


def test_learn_extension_never_writes_yaml_for_existing_extension(runtime_instance):
    """Extension already curated in yaml is a no-op too (belt-and-braces)."""
    before = _read_yaml_bytes()
    runtime_instance._learn_extension(".lisp", "evaluate this expression")
    after = _read_yaml_bytes()
    assert before == after


def test_learn_extension_rejects_non_source_extension(runtime_instance, capsys):
    """Non-source extensions hit the early refuse-branch and print a warning."""
    before = _read_yaml_bytes()
    runtime_instance._learn_extension(".png", "generate a PNG")
    after = _read_yaml_bytes()
    assert before == after
    out = capsys.readouterr().out
    assert "Refusing to learn non-source extension" in out


def test_learn_extension_prints_observability_note_for_source_ext(runtime_instance, capsys):
    """Accepted source extension logs a visible non-persisted note so
    operators can see what the LLM fallback returned without having to
    diff the yaml."""
    runtime_instance._learn_extension(".rs", "write a rust program")
    out = capsys.readouterr().out
    # Message must make it clear the value was NOT persisted.
    assert "not persisted" in out
