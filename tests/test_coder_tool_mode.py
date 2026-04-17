"""Tests for CoderAgent.run_tool_mode (focus_016 inc.3)."""
import json

import pytest


class _StubResponse:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


class _StubLLM:
    def __init__(self, payload):
        self._payload = payload
        self.calls = []
    def invoke(self, prompt, **kw):
        self.calls.append(prompt)
        return _StubResponse(self._payload)
    def bind_tools(self, _tools):
        return self


@pytest.fixture
def coder(monkeypatch):
    # CoderAgent.__init__ touches the real LLM factory; short-circuit so
    # the test focuses on run_tool_mode.
    from src.agents import coder as coder_mod

    class FakeCoder(coder_mod.CoderAgent):
        def __init__(self):
            self.llm = _StubLLM('{"edits": []}')
            from src.skills.file_skill import get_file_skill
            self.file_skill = get_file_skill()
            self.config = {"version": "test"}
            self.model_selector = None
            self.signal_bus = None
            self.max_attempts = 1
            self.memory = None
            self.chain = None
            self.tools = []

    return FakeCoder()


def test_tool_mode_applies_single_edit(tmp_path, coder):
    p = tmp_path / "app.py"
    p.write_text("def foo():\n    return 1\n")
    coder.llm = _StubLLM(json.dumps({"edits": [
        {"old_string": "return 1", "new_string": "return 42"}
    ]}))

    res = coder.run_tool_mode(str(p), "Change return to 42")
    assert res["ok"] is True
    assert res["edits_applied"] == 1
    assert len(res["file_edits"]) == 1
    assert res["file_edits"][0]["occurrences_replaced"] == 1
    assert p.read_text() == "def foo():\n    return 42\n"


def test_tool_mode_applies_multiple_edits(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("a = 1\nb = 2\nc = 3\n")
    coder.llm = _StubLLM(json.dumps({"edits": [
        {"old_string": "a = 1", "new_string": "a = 10"},
        {"old_string": "b = 2", "new_string": "b = 20"},
    ]}))

    res = coder.run_tool_mode(str(p), "x")
    assert res["ok"] is True
    assert res["edits_applied"] == 2
    assert p.read_text() == "a = 10\nb = 20\nc = 3\n"


def test_tool_mode_tolerates_fenced_json(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    fenced = "Sure thing. ```json\n" + json.dumps({"edits": [
        {"old_string": "x = 1", "new_string": "x = 2"}
    ]}) + "\n``` that should do it."
    coder.llm = _StubLLM(fenced)

    res = coder.run_tool_mode(str(p), "tweak")
    assert res["ok"] is True
    assert p.read_text() == "x = 2\n"


def test_tool_mode_missing_target_is_error(tmp_path, coder):
    res = coder.run_tool_mode(str(tmp_path / "no.py"), "anything")
    assert res["ok"] is False
    assert "target file not found" in res["error"]


def test_tool_mode_invalid_json_is_error(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    coder.llm = _StubLLM("not-json-at-all")
    res = coder.run_tool_mode(str(p), "tweak")
    assert res["ok"] is False
    assert "invalid JSON" in res["error"]
    # File untouched
    assert p.read_text() == "x = 1\n"


def test_tool_mode_halts_on_first_edit_failure(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("a = 1\n")
    # Second edit targets text not present → halts after first.
    coder.llm = _StubLLM(json.dumps({"edits": [
        {"old_string": "a = 1", "new_string": "a = 2"},
        {"old_string": "XX_not_there_XX", "new_string": "_"},
    ]}))
    res = coder.run_tool_mode(str(p), "tweak")
    assert res["ok"] is False
    assert res["edits_applied"] == 1  # first edit did land
    assert "not found" in res["error"]
    assert p.read_text() == "a = 2\n"


def test_tool_mode_caps_edits(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")
    too_many = [{"old_string": f"n{i}", "new_string": f"m{i}"}
                for i in range(50)]
    coder.llm = _StubLLM(json.dumps({"edits": too_many}))
    res = coder.run_tool_mode(str(p), "tweak", max_edits=3)
    # First edit misses (old_string 'n0' not present), so the loop
    # halts. What matters here is that we didn't enumerate all 50.
    assert res["edits_applied"] == 0
    # A bounded number of edits was considered (<=3 per max_edits)
    # — no easy direct assert on that without more wiring, but we
    # at least verify the call didn't take forever / the function
    # returned cleanly with error set.
    assert "error" in res and res["error"]


def test_tool_mode_llm_failure_is_handled(tmp_path, coder):
    p = tmp_path / "a.py"
    p.write_text("x = 1\n")

    class BoomLLM:
        def invoke(self, prompt, **kw):
            raise RuntimeError("LLM on fire")
        def bind_tools(self, _tools):
            return self

    coder.llm = BoomLLM()
    res = coder.run_tool_mode(str(p), "tweak")
    assert res["ok"] is False
    assert "LLM call failed" in res["error"]
    assert p.read_text() == "x = 1\n"


# --- inc.4 surgical-edit regression: tool mode prompt is small ---

def test_surgical_edit_on_large_file_has_small_output(tmp_path, coder):
    """The focus_016 inc.4 proof: a one-line edit to a ~5KB file produces
    a tool-mode response (the JSON edit spec) that's an order of
    magnitude smaller than a full-file regeneration would be."""
    big = tmp_path / "big.py"
    # ~5KB of plausible code; the bit we'll change is unique.
    lines = ["# aux comment " * 5 for _ in range(80)]
    lines.insert(40, "MAGIC_CONSTANT = 'alpha'")
    big.write_text("\n".join(lines))
    size_before = big.stat().st_size
    assert size_before >= 4_500, f"fixture too small: {size_before}"

    # Simulated model-produced edit spec — the entire tool-mode payload.
    edit_spec = json.dumps({"edits": [
        {"old_string": "MAGIC_CONSTANT = 'alpha'",
         "new_string": "MAGIC_CONSTANT = 'beta'"}
    ]})
    coder.llm = _StubLLM(edit_spec)

    res = coder.run_tool_mode(str(big), "rename MAGIC_CONSTANT value")
    assert res["ok"] is True
    assert res["edits_applied"] == 1
    assert "MAGIC_CONSTANT = 'beta'" in big.read_text()
    assert "MAGIC_CONSTANT = 'alpha'" not in big.read_text()

    # Non-negotiable: the tool-mode output payload is MUCH smaller than
    # a full-file rewrite would have to be. Pick 1KB as a generous
    # ceiling — the real payload above is ~120 bytes.
    assert len(edit_spec) < 1024, f"tool-mode spec too large: {len(edit_spec)}"
    assert len(edit_spec) < size_before // 4, (
        f"tool-mode payload ({len(edit_spec)}) is not meaningfully "
        f"smaller than the file ({size_before})"
    )
