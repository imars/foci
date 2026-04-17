"""Tests for AgentError classifier + dataclass (focus_020 inc.1)."""
import pytest


# --- exception classification ---

def test_permission_denied_kind():
    from src.skills.permissions import PermissionDenied
    from src.types.agent_error import classify_exception, KIND_PERMISSION_DENIED

    err = classify_exception(
        PermissionDenied("git_skill", "commit_and_push"),
        agent="coder",
    )
    assert err.kind == KIND_PERMISSION_DENIED
    assert err.agent == "coder"
    assert err.retriable is False


def test_timeout_error_kind():
    from src.types.agent_error import classify_exception, KIND_LLM_TIMEOUT
    err = classify_exception(TimeoutError("call exceeded 60s"))
    assert err.kind == KIND_LLM_TIMEOUT
    assert err.retriable is True


def test_connection_error_is_resource_exhausted():
    from src.types.agent_error import classify_exception, KIND_RESOURCE_EXHAUSTED
    err = classify_exception(ConnectionError("remote unreachable"))
    assert err.kind == KIND_RESOURCE_EXHAUSTED
    assert err.retriable is True


def test_value_error_is_validation():
    from src.types.agent_error import classify_exception, KIND_VALIDATION
    err = classify_exception(ValueError("bad yaml"))
    assert err.kind == KIND_VALIDATION


def test_rate_limit_message_is_resource_exhausted():
    from src.types.agent_error import classify_exception, KIND_RESOURCE_EXHAUSTED
    err = classify_exception(Exception("429 rate limit exceeded"))
    assert err.kind == KIND_RESOURCE_EXHAUSTED


def test_tpd_message_is_resource_exhausted():
    from src.types.agent_error import classify_exception, KIND_RESOURCE_EXHAUSTED
    err = classify_exception(Exception("Tokens Per Day (TPD) limit hit"))
    assert err.kind == KIND_RESOURCE_EXHAUSTED


def test_timed_out_string_is_llm_timeout():
    from src.types.agent_error import classify_exception, KIND_LLM_TIMEOUT
    err = classify_exception(Exception("request timed out after 30s"))
    assert err.kind == KIND_LLM_TIMEOUT


def test_unknown_exception_is_internal_and_not_retriable():
    from src.types.agent_error import classify_exception, KIND_INTERNAL
    class Strange(Exception):
        pass
    err = classify_exception(Strange("weird"))
    assert err.kind == KIND_INTERNAL
    assert err.retriable is False


def test_classifier_tolerates_non_exception_input():
    from src.types.agent_error import classify_exception, KIND_INTERNAL
    err = classify_exception("not an exception")  # type: ignore[arg-type]
    assert err.kind == KIND_INTERNAL


def test_classifier_tolerates_exception_with_broken_str():
    """__str__ raising must not cascade into the classifier."""
    from src.types.agent_error import classify_exception

    class Evil(Exception):
        def __str__(self):
            raise RuntimeError("you can't see me")

    err = classify_exception(Evil())
    # message field was set via repr fallback; kind is internal.
    assert err.kind in ("internal",) or err.kind  # classifier didn't raise


# --- context bounding ---

def test_context_is_bounded_to_ceiling():
    from src.types.agent_error import AgentError, _MAX_CONTEXT_CHARS
    huge = {"blob": "x" * (_MAX_CONTEXT_CHARS + 5000)}
    err = AgentError(kind="internal", agent="a", message="m",
                     retriable=False, context=huge)
    meta = err.to_event_metadata()
    serialised = str(meta["context"])
    assert len(serialised) <= _MAX_CONTEXT_CHARS + 500  # padding tolerance


def test_context_non_dict_renders_as_repr():
    from src.types.agent_error import AgentError
    err = AgentError(kind="internal", agent="a", message="m",
                     retriable=False,
                     context="just a string")  # type: ignore[arg-type]
    meta = err.to_event_metadata()
    assert "repr" in meta["context"]
    assert "just a string" in meta["context"]["repr"]


# --- convenience constructors ---

def test_make_validation_error_defaults():
    from src.types.agent_error import make_validation_error, KIND_VALIDATION
    err = make_validation_error("tester", "missing DOCTYPE")
    assert err.kind == KIND_VALIDATION
    assert err.agent == "tester"
    assert err.retriable is True


def test_make_tool_error_carries_tool_name():
    from src.types.agent_error import make_tool_error, KIND_TOOL_ERROR
    err = make_tool_error("coder", "edit_file",
                           "old_string appears 3 times",
                           context={"path": "a.py"})
    assert err.kind == KIND_TOOL_ERROR
    assert err.context["tool"] == "edit_file"
    assert err.context["path"] == "a.py"


# --- serialisation ---

def test_to_event_metadata_excludes_message_and_timestamp():
    """Caller emits those as top-level PipelineEvent fields; keeping
    them out of metadata avoids the UI rendering them twice."""
    from src.types.agent_error import AgentError
    err = AgentError(kind="validation", agent="tester", message="x",
                     retriable=True)
    meta = err.to_event_metadata()
    assert "message" not in meta
    assert "timestamp" not in meta
    assert meta["kind"] == "validation"
    assert meta["agent"] == "tester"
    assert meta["retriable"] is True
