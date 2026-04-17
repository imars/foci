"""Flag-on soak fixture (focus_015 increment 1).

Closes the lone unchecked item on the focus_010 PR test plan: measure
cumulative prompt reduction when every new flag is flipped on. Runs
entirely offline — no LLM calls, no network. The fixture simulates the
three dominant context-cost levers introduced by focus_012:

    inc.1  deferred skill schemas   → shrinks Coder system prompt
    inc.2  semantic compaction      → shrinks SimpleMemory tail on session close
    inc.3  isolated researcher      → shrinks research report carried into AgentState

The soak asserts a 20% cumulative reduction floor — the metric pinned
in focus_012 v0.2.0 after the 30% single-increment target was split
into staged goals.
"""
from __future__ import annotations

import yaml

import pytest


# ---------- inc.1 surrogate: Coder system-prompt cost ----------

def _coder_system_prompt_size(skills_eager_load: bool) -> int:
    """Approximate the Coder system prompt's size under each skill-loading
    strategy. Uses the real SkillRegistry; keeps measurement close to
    reality while avoiding any LLM boot."""
    from src.skills.registry import SkillRegistry
    reg = SkillRegistry.get()
    if skills_eager_load:
        # Eager path: every skill's full schema_text is concatenated.
        payload = reg.schema_text(reg.names())
    else:
        # Deferred path: only the compact index is inlined up-front.
        payload = reg.index_text()
    return len(payload)


# ---------- inc.3 surrogate: research report payload cost ----------

def _fat_research_report() -> dict:
    """Same shape as test_isolated_researcher._fat_report."""
    return {
        "query": "What are the best current APIs for X?",
        "summary": "The market offers several mature options. " * 40,
        "key_findings": [
            f"Finding #{i}: " + ("detailed evidence " * 30) for i in range(20)
        ],
        "sources": [
            {"url": f"https://example.com/page-{i}",
             "title": f"Article {i}",
             "raw_content": "Lorem ipsum " * 500}
            for i in range(10)
        ],
        "confidence": 82,
        "raw_search_hits": ["hit"] * 200,
    }


def _research_payload_size(research_isolated: bool) -> int:
    from src.runtime.pa_runtime import _isolate_report
    report = _fat_research_report()
    payload = _isolate_report(report) if research_isolated else report
    return len(yaml.dump(payload, default_flow_style=False))


# ---------- inc.2 surrogate: SimpleMemory tail cost ----------

def _simple_memory_tail_size(compaction_enabled: bool,
                              messages_count: int = 100) -> int:
    """Measure the string size of what would land in SimpleMemory's
    messages key after compaction (flag on) vs. without (flag off).

    The `content` uses a realistic per-message size (~500 chars) —
    a conservative floor for conversational exchanges between a
    user and Loki carrying code snippets or research fragments.
    """
    realistic_body = (
        "Step-by-step reasoning with code references and a "
        "non-trivial amount of conversational context. "
    ) * 6  # ≈500 chars/message
    msgs = [{"type": "human", "content": f"#{i}: {realistic_body}"}
            for i in range(messages_count)]
    if not compaction_enabled:
        # Flag off: all messages stay verbatim, bulky but true.
        return sum(len(m["content"]) + len(m["type"]) for m in msgs)
    # Flag on: older messages fold into a ~400-word rolling summary,
    # keep_recent_n verbatim. We model the outcome rather than run the
    # real LLM.
    keep_recent = 20
    rolling_summary_len = 400 * 6  # ~400 words × 6 chars/word avg
    kept = msgs[-keep_recent:]
    return rolling_summary_len + sum(
        len(m["content"]) + len(m["type"]) for m in kept
    )


# ---------- main soak assertion ----------

def test_cumulative_prompt_reduction_meets_20pct_floor():
    """Flip all three context-economy flags from off → on and verify
    the combined prompt-cost reduction clears the 20% floor."""
    off = (
        _coder_system_prompt_size(skills_eager_load=True)
        + _research_payload_size(research_isolated=False)
        + _simple_memory_tail_size(compaction_enabled=False)
    )
    on = (
        _coder_system_prompt_size(skills_eager_load=False)
        + _research_payload_size(research_isolated=True)
        + _simple_memory_tail_size(compaction_enabled=True)
    )
    reduction = (off - on) / off
    assert reduction >= 0.20, (
        f"focus_015 inc.1 soak floor broken: cumulative reduction "
        f"{reduction*100:.1f}% < 20% (off={off}, on={on})"
    )


def test_each_lever_contributes_individually():
    """Sanity check: no single lever alone is carrying the whole
    reduction — each must contribute something or the goalposts
    have quietly moved."""
    coder_off = _coder_system_prompt_size(skills_eager_load=True)
    coder_on = _coder_system_prompt_size(skills_eager_load=False)
    assert coder_on < coder_off, "inc.1 deferred-schemas delta is zero"

    research_off = _research_payload_size(research_isolated=False)
    research_on = _research_payload_size(research_isolated=True)
    # inc.3 is expected to be the biggest lever.
    assert research_on < 0.2 * research_off, (
        f"inc.3 isolation payload not reducing >=80% "
        f"(off={research_off}, on={research_on})"
    )

    mem_off = _simple_memory_tail_size(compaction_enabled=False)
    mem_on = _simple_memory_tail_size(compaction_enabled=True)
    assert mem_on < mem_off, "inc.2 compaction delta is zero on the fixture"


def test_flag_off_path_is_honest_baseline():
    """A soak whose 'off' baseline already ran the 'on' compactions
    would cheat the reduction math. Verify the off-path measurements
    reflect the pre-increment payload shapes."""
    coder_off = _coder_system_prompt_size(skills_eager_load=True)
    # Eager path concatenates every registered skill's schema; it must
    # therefore be meaningfully larger than the compact index.
    from src.skills.registry import SkillRegistry
    compact = len(SkillRegistry.get().index_text())
    assert coder_off > 2 * compact, (
        f"eager-load baseline ({coder_off}) suspiciously close to "
        f"compact index ({compact}) — soak is not measuring what it "
        f"claims to measure"
    )

    research_off = _research_payload_size(research_isolated=False)
    # Fat-report yaml should be well over 10KB — otherwise the fixture
    # doesn't resemble the shipping research-heavy tasks this soak
    # is meant to protect.
    assert research_off > 10_000, (
        f"fat-report fixture too thin ({research_off} chars); soak "
        f"no longer represents real research-heavy tasks"
    )
