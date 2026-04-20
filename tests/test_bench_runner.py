"""Unit tests for scripts/bench_lisp_vs_default.py pure helpers.

No network (the API fallback in _load_output is monkeypatched), no
LLM, no filesystem writes into the repo. These guard three bits of
the runner that are easy to break silently: version extraction from
output paths, the missing-path branch of _load_output, and the
scoring tally that backs `<stamp>_raw.md`.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_BENCH = Path(__file__).resolve().parents[1] / "scripts" / "bench_lisp_vs_default.py"
_spec = importlib.util.spec_from_file_location("bench_lisp_vs_default", _BENCH)
bench = importlib.util.module_from_spec(_spec)
# dataclass decorator looks the module up in sys.modules during class
# construction — register before exec_module or @dataclass will blow up.
sys.modules["bench_lisp_vs_default"] = bench
_spec.loader.exec_module(bench)  # type: ignore[union-attr]


def test_version_re_extracts_vn_from_output_path() -> None:
    m = bench._VERSION_RE.search("out/foo/v3/foo.lisp")
    assert m is not None
    assert int(m.group(1)) == 3


def test_load_output_returns_none_for_missing_path(monkeypatch) -> None:
    # Stub the API fallback so this test never touches the network. Real
    # _http_get_bytes would hit localhost:7860 and either 404 (server up)
    # or ECONNREFUSED/timeout (server down) — both eventually return None
    # via _load_output's broad except, but we want determinism here.
    monkeypatch.setattr(bench, "_http_get_bytes", lambda *a, **kw: None)

    assert bench._load_output("") is None
    assert bench._load_output("/nonexistent/path/does/not/exist.xyz") is None
    assert bench._load_output("out/does-not-exist/v1/foo.lisp") is None


def test_score_results_deterministic_tally() -> None:
    R = bench.RunResult
    results = [
        R(task_id="a", variant="lisp", prompt="", success=True, iterations=2),
        R(task_id="a", variant="default", prompt="", success=False, iterations=5),
        R(task_id="b", variant="lisp", prompt="", success=True, iterations=4),
        R(task_id="b", variant="default", prompt="", success=True, iterations=2),
        R(task_id="c", variant="lisp", prompt="", success=False, iterations=3),
        R(task_id="c", variant="default", prompt="", success=False, iterations=3),
    ]
    assert bench.score_results(results) == (1, 1, 1)
