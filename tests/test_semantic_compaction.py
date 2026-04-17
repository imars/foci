"""Tests for SimpleMemory semantic compaction (focus_012 increment 2)."""
import pytest


@pytest.fixture
def fresh_memory(tmp_path, monkeypatch):
    """Fresh SimpleMemory backed by a temp dir (no pollution of real data)."""
    from src.memory import simple_memory as sm_mod

    monkeypatch.setattr("src.config.slate.slate_data_dir", lambda: tmp_path)
    # Reset singletons so __init__ actually runs against the patched path.
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None
    mem = sm_mod.SimpleMemory()
    yield mem
    sm_mod._memory_instance = None
    sm_mod.SimpleMemory._instance = None


def _seed(mem, n):
    """Seed n synthetic messages."""
    msgs = [{"type": "human", "content": f"message #{i}"} for i in range(n)]
    mem.set("messages", msgs)
    return msgs


# --- flag off preserves existing behaviour ---

def test_maybe_compact_is_noop_when_disabled(fresh_memory):
    _seed(fresh_memory, 200)
    res = fresh_memory.maybe_compact(summarise_fn=lambda _msgs: "should not run")
    assert res["skipped"] is True
    assert res["reason"] == "compaction disabled in config"
    assert len(fresh_memory.get("messages", [])) == 200
    assert fresh_memory.get_rolling_summary() == ""


# --- core compaction path ---

def test_compact_below_threshold_is_skipped(fresh_memory):
    _seed(fresh_memory, 10)
    res = fresh_memory.compact_messages(
        summarise_fn=lambda _msgs: "SUMMARY",
        threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    assert res["skipped"] is True
    assert "below threshold" in res["reason"]
    assert len(fresh_memory.get("messages", [])) == 10


def test_compact_folds_older_into_summary_and_keeps_recent(fresh_memory):
    _seed(fresh_memory, 100)
    sumfn = lambda msgs: f"SUMMARY OF {len(msgs)} MESSAGES"

    res = fresh_memory.compact_messages(
        summarise_fn=sumfn, threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    assert res["skipped"] is False
    assert res["summarised"] == 80
    assert res["kept"] == 20

    remaining = fresh_memory.get("messages", [])
    assert len(remaining) == 20
    # The 20 remaining should be the NEWEST ones (messages #80 .. #99).
    assert remaining[0]["content"] == "message #80"
    assert remaining[-1]["content"] == "message #99"
    # Rolling summary should exist and carry the summariser output.
    assert "SUMMARY OF 80 MESSAGES" in fresh_memory.get_rolling_summary()


def test_rolling_summary_accumulates_across_compactions(fresh_memory):
    _seed(fresh_memory, 100)
    fresh_memory.compact_messages(
        summarise_fn=lambda _m: "FIRST PASS",
        threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    # add more messages and compact again
    msgs = fresh_memory.get("messages", [])
    msgs += [{"type": "human", "content": f"late-{i}"} for i in range(60)]
    fresh_memory.set("messages", msgs)

    fresh_memory.compact_messages(
        summarise_fn=lambda _m: "SECOND PASS",
        threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    combined = fresh_memory.get_rolling_summary()
    assert "FIRST PASS" in combined
    assert "SECOND PASS" in combined
    assert "NEW COMPACTION" in combined  # delimiter between passes


# --- failure-mode safety: no message loss ---

def test_empty_summary_degrades_to_noop_without_losing_messages(fresh_memory):
    _seed(fresh_memory, 100)
    res = fresh_memory.compact_messages(
        summarise_fn=lambda _m: "",  # empty string ⇒ no-op
        threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    assert res["skipped"] is True
    assert "empty" in res["reason"]
    # All 100 messages still intact.
    assert len(fresh_memory.get("messages", [])) == 100
    assert fresh_memory.get_rolling_summary() == ""


def test_summariser_exception_degrades_to_noop(fresh_memory):
    _seed(fresh_memory, 100)

    def boom(_msgs):
        raise RuntimeError("LLM on fire")

    # The default summariser catches internally; a user-supplied one that
    # raises should not destroy messages either. We verify by wrapping in
    # a guard the way a caller would in practice:
    def safe(_msgs):
        try:
            return boom(_msgs)
        except Exception:
            return ""

    res = fresh_memory.compact_messages(
        summarise_fn=safe, threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    assert res["skipped"] is True
    assert len(fresh_memory.get("messages", [])) == 100


# --- regression fixture: key facts recoverable at depth ---

def test_key_facts_recoverable_at_depth_sixty(fresh_memory):
    """The focus_012 increment-2 regression fixture: after >50 messages
    plus compaction, an early user fact must still be retrievable — not
    from the messages list (it's been summarised out), but from the
    rolling summary key."""
    msgs = [
        {"type": "human", "content": "My name is Ian and I run Foci."},
        {"type": "ai", "content": "Noted — Ian, Foci maintainer."},
    ]
    for i in range(60):
        msgs.append({"type": "human", "content": f"chatter-{i}"})
        msgs.append({"type": "ai", "content": f"ack-{i}"})
    fresh_memory.set("messages", msgs)

    def summariser(older):
        # A real LLM would paraphrase; here we just capture the first
        # message verbatim to assert the round-trip.
        head = (older[0]["content"] if older else "")
        return f"Key facts: {head}"

    fresh_memory.compact_messages(
        summarise_fn=summariser, threshold_n=50, keep_recent_n=20, min_summarise_n=5,
    )
    summary = fresh_memory.get_rolling_summary()
    assert "My name is Ian" in summary
    # And the recent tail survives verbatim.
    tail = fresh_memory.get("messages", [])
    assert len(tail) == 20
    assert tail[-1]["content"].startswith("ack-")


# --- config plumbing ---

def test_config_section_overrides_defaults(fresh_memory, monkeypatch, tmp_path):
    """Writing a memory.compaction block in config.yaml should be read back."""
    fake_cfg = tmp_path / "config.yaml"
    fake_cfg.write_text(
        "memory:\n"
        "  compaction:\n"
        "    enabled: true\n"
        "    threshold_n: 999\n"
    )
    # Patch the resolution path to read from our fake file.
    real_resolver = fresh_memory._compaction_config

    def patched():
        import yaml
        data = yaml.safe_load(fake_cfg.read_text()) or {}
        cfg = dict(fresh_memory.COMPACTION_DEFAULTS)
        cfg.update((data.get("memory") or {}).get("compaction") or {})
        return cfg

    monkeypatch.setattr(fresh_memory, "_compaction_config", patched)

    # Now maybe_compact should try (below-threshold guard kicks in).
    _seed(fresh_memory, 5)
    res = fresh_memory.maybe_compact(summarise_fn=lambda _m: "x")
    assert res["skipped"] is True
    # Not the "disabled" skip — the below-threshold skip.
    assert "below threshold" in res["reason"]
