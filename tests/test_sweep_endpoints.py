"""REST endpoint tests for sweep + promote.

Direct async invocation pattern, same as test_likes_endpoints.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException


SAMPLE = """<!doctype html><html><head><style>
:root { --bg: #111; --fg: #eee; --accent: #58a6ff; }
</style></head><body></body></html>"""


@pytest.fixture
def out_root(tmp_path, monkeypatch):
    root = tmp_path / "out"
    root.mkdir()
    monkeypatch.setattr("src.api.server.OUT_DIR", root)
    return root


def _mk_version(out_root: Path, slug: str, version: int,
                source: str = SAMPLE) -> None:
    vdir = out_root / slug / f"v{version}"
    vdir.mkdir(parents=True)
    (vdir / f"{slug}.html").write_text(source)


def _run(coro):
    return asyncio.run(coro)


def test_sweep_endpoint_returns_variants(out_root):
    from src.api.server import run_sweep
    _mk_version(out_root, "foo", 1)
    result = _run(run_sweep("foo", {"count": 4}))
    assert result["axis"] == "palette"
    assert result["base_version"] == 1
    assert 1 <= len(result["variants"]) <= 4


def test_sweep_endpoint_rejects_unknown_axis(out_root):
    from src.api.server import run_sweep
    _mk_version(out_root, "foo", 1)
    with pytest.raises(HTTPException) as exc:
        _run(run_sweep("foo", {"axis": "typography"}))
    assert exc.value.status_code == 400


def test_sweep_endpoint_409_when_no_root_vars(out_root):
    from src.api.server import run_sweep
    _mk_version(out_root, "foo", 1,
                source="<html><body>bare</body></html>")
    with pytest.raises(HTTPException) as exc:
        _run(run_sweep("foo"))
    assert exc.value.status_code == 409


def test_sweep_endpoint_404_when_project_missing(out_root):
    from src.api.server import run_sweep
    with pytest.raises(HTTPException) as exc:
        _run(run_sweep("ghost"))
    assert exc.value.status_code == 404


def test_promote_creates_pinned_new_version(out_root):
    from src.api.server import run_sweep, promote_sweep_variant
    _mk_version(out_root, "foo", 1)
    batch = _run(run_sweep("foo", {"count": 3}))
    variant = batch["variants"][0]
    result = _run(promote_sweep_variant("foo", batch["batch_id"],
                                        variant["version"]))
    assert result["new_version"] == 2
    assert result["like"]["base_version"] == "v2"
    assert (out_root / "foo" / "v2" / "foo.html").is_file()


def test_promote_missing_variant_404(out_root):
    from src.api.server import promote_sweep_variant
    with pytest.raises(HTTPException) as exc:
        _run(promote_sweep_variant("foo", "palette-zzz", 1))
    assert exc.value.status_code == 404


def test_sweep_endpoint_with_sub_project(out_root):
    """The sub_project query param is honoured end-to-end: the sweep
    reads the nested base and writes variants under the nested tree.
    """
    from src.api.server import run_sweep
    sub_dir = out_root / "app" / "display-tex" / "v1"
    sub_dir.mkdir(parents=True)
    (sub_dir / "display-tex.html").write_text(SAMPLE)
    result = _run(run_sweep("app", {"count": 3}, sub_project="display-tex"))
    assert result["sub_project"] == "display-tex"
    assert result["base_version"] == 1
    # Variants live under the nested tree.
    for v in result["variants"]:
        assert "/app/display-tex/sweeps/" in v["preview_url"]


def test_rejects_path_traversal_in_sub_project(out_root):
    from src.api.server import run_sweep
    with pytest.raises(HTTPException) as exc:
        _run(run_sweep("foo", sub_project="../../etc"))
    assert exc.value.status_code == 400


def test_rejects_path_traversal_in_batch_id(out_root):
    from src.api.server import get_sweep_batch, promote_sweep_variant
    with pytest.raises(HTTPException) as exc:
        _run(get_sweep_batch("foo", "../../../etc/passwd"))
    assert exc.value.status_code == 400
    with pytest.raises(HTTPException) as exc2:
        _run(promote_sweep_variant("foo", "../../bad", 1))
    assert exc2.value.status_code == 400


def test_batch_id_unique_under_rapid_sweeps(out_root):
    """Running two sweeps back-to-back must not collide on the same
    directory. The nanosecond + random suffix guarantees distinct ids
    even when wall-clock seconds match.
    """
    from src.api.server import run_sweep
    _mk_version(out_root, "foo", 1)
    batch1 = _run(run_sweep("foo", {"count": 2}))
    batch2 = _run(run_sweep("foo", {"count": 2}))
    assert batch1["batch_id"] != batch2["batch_id"]


def test_get_sweep_batch_reload(out_root):
    from src.api.server import run_sweep, get_sweep_batch
    _mk_version(out_root, "foo", 1)
    batch = _run(run_sweep("foo", {"count": 3}))
    reload = _run(get_sweep_batch("foo", batch["batch_id"]))
    assert reload["batch_id"] == batch["batch_id"]
    assert len(reload["variants"]) == len(batch["variants"])
