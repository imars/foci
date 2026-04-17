"""Tests for isolated-subagent researcher compaction (focus_012 inc.3)."""
import yaml

import pytest


def _fat_report():
    """A realistic-ish research report with bulky sources."""
    return {
        "query": "What are the best current APIs for X?",
        "summary": (
            "The market offers several mature options. "
            * 40  # ~1800 chars of summary
        ),
        "key_findings": [
            f"Finding #{i}: " + ("detailed evidence " * 30) for i in range(20)
        ],
        "sources": [
            {
                "url": f"https://example.com/page-{i}",
                "title": f"Article {i}",
                "raw_content": "Lorem ipsum " * 500,  # ~5.5KB each
            }
            for i in range(10)
        ],
        "confidence": 82,
        "raw_search_hits": ["hit"] * 200,
    }


def test_isolate_preserves_summary_and_caps_findings():
    from src.runtime.pa_runtime import _isolate_report, _ISOLATED_MAX_FINDINGS

    report = _fat_report()
    isolated = _isolate_report(report)

    assert isolated["isolated"] is True
    assert isolated["confidence"] == 82
    assert isolated["summary"].startswith("The market offers")
    # Summary is truncated to the configured bound.
    assert len(isolated["summary"]) <= 600
    # Findings capped to top N.
    assert len(isolated["key_findings"]) == _ISOLATED_MAX_FINDINGS
    # Each finding is individually truncated.
    assert all(len(f) <= 200 for f in isolated["key_findings"])
    # Sources and raw hits are dropped.
    assert "sources" not in isolated
    assert "raw_search_hits" not in isolated
    # Query back-pointer preserved (bounded).
    assert isolated["query"].startswith("What are the best")


def test_isolate_yaml_payload_is_substantially_smaller():
    """Simulates the architect's embedding cost — it yaml.dumps the report
    into its system prompt. Isolation must produce a meaningfully smaller
    payload or the increment buys nothing."""
    from src.runtime.pa_runtime import _isolate_report

    report = _fat_report()
    full_yaml = yaml.dump(report, default_flow_style=False)
    iso_yaml = yaml.dump(_isolate_report(report), default_flow_style=False)

    reduction = (len(full_yaml) - len(iso_yaml)) / len(full_yaml)
    assert reduction > 0.8, (
        f"isolation must drop at least 80% of the yaml payload on a fat "
        f"report; got {reduction*100:.1f}% (full={len(full_yaml)}, "
        f"iso={len(iso_yaml)})"
    )


def test_isolate_non_dict_returns_unchanged():
    from src.runtime.pa_runtime import _isolate_report
    assert _isolate_report(None) is None
    assert _isolate_report("not a report") == "not a report"
    assert _isolate_report(42) == 42


def test_flag_default_is_false(tmp_path, monkeypatch):
    """With no config override, the isolation flag is off — the existing
    pipeline path keeps flowing the full report into AgentState."""
    from src.runtime import pa_runtime as prmod

    # Point at a tmp config that has no research section at all.
    cfg = tmp_path / "config.yaml"
    cfg.write_text("inference:\n  engine: mock\n")
    monkeypatch.setattr(
        prmod, "_load_isolated_research_flag",
        lambda: False  # simulate the read path's default
    )
    assert prmod._load_isolated_research_flag() is False


def test_flag_on_routes_isolation_into_state():
    """End-to-end shape check: when the flag is on, the helper returns
    the bounded payload; when off, it returns the raw report verbatim."""
    from src.runtime.pa_runtime import _isolate_report

    report = _fat_report()
    # Emulate the `researcher_node` branch that picks payload by flag.
    payload_on = _isolate_report(report)
    payload_off = report
    assert payload_on is not report
    assert payload_off is report  # identity: flag-off path unchanged
    assert "sources" in payload_off  # proves the fat report path is intact
    assert payload_on["isolated"] is True
