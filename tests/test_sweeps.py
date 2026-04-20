"""Tests for coder-free parameter sweeps (design §2.6).

Covers M1.5 helpers in ``src/skills/sweeps.py``: CSS variable
extraction/substitution, sweep generation, and promote-and-pin.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.skills.sweeps import (
    available_palettes,
    extract_root_vars,
    load_batch,
    promote_variant,
    run_palette_sweep,
    substitute_root_vars,
)


SAMPLE_HTML_WITH_ROOT = """\
<!doctype html>
<html>
<head>
<style>
:root {
  --bg: #111;
  --fg: #eee;
  --accent: #58a6ff;
  --muted: #666;
  --surface: #222;
}
body { background: var(--bg); color: var(--fg); }
</style>
</head>
<body><h1>Hello</h1></body>
</html>
"""


SAMPLE_HTML_NO_ROOT = """\
<!doctype html>
<html><body style="background:#111;color:#eee"><h1>Hello</h1></body></html>
"""


@pytest.fixture
def out_root(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    return root


def _mk_version(out_root: Path, slug: str, version: int,
                source: str = SAMPLE_HTML_WITH_ROOT,
                sub: str | None = None) -> Path:
    parts = [slug]
    if sub:
        parts.append(sub)
    parts.append(f"v{version}")
    vdir = out_root.joinpath(*parts)
    vdir.mkdir(parents=True)
    (vdir / f"{slug}.html").write_text(source)
    return vdir


# --- CSS extraction / substitution ---

def test_extract_root_vars_returns_all_decls():
    vars_ = extract_root_vars(SAMPLE_HTML_WITH_ROOT)
    assert vars_["--bg"] == "#111"
    assert vars_["--fg"] == "#eee"
    assert vars_["--accent"] == "#58a6ff"
    assert len(vars_) == 5


def test_extract_root_vars_empty_when_no_root():
    assert extract_root_vars(SAMPLE_HTML_NO_ROOT) == {}


def test_substitute_root_vars_replaces_matching():
    out = substitute_root_vars(SAMPLE_HTML_WITH_ROOT,
                               {"--bg": "#000000", "--fg": "#ffffff"})
    new_vars = extract_root_vars(out)
    assert new_vars["--bg"] == "#000000"
    assert new_vars["--fg"] == "#ffffff"
    # Untouched vars preserved.
    assert new_vars["--accent"] == "#58a6ff"


def test_substitute_root_vars_does_not_add_new_decls():
    """Sweeps are a pure substitution over the existing :root set;
    variables the base doesn't declare must not appear."""
    out = substitute_root_vars(SAMPLE_HTML_WITH_ROOT,
                               {"--new-variable": "#abc"})
    assert "--new-variable" not in extract_root_vars(out)


def test_substitute_root_vars_noop_without_root():
    assert substitute_root_vars(SAMPLE_HTML_NO_ROOT,
                                {"--bg": "#000"}) == SAMPLE_HTML_NO_ROOT


# --- sweep generation ---

def test_run_palette_sweep_renders_variants(out_root):
    _mk_version(out_root, "foo", 1)
    batch = run_palette_sweep("foo", base_version=1,
                              out_root=str(out_root))
    assert batch.axis == "palette"
    assert batch.base_version == 1
    assert len(batch.variants) >= 5   # at least most curated palettes apply
    # Each variant has an existing HTML on disk with substituted vars.
    for v in batch.variants:
        content = Path(v.path).read_text(encoding="utf-8")
        vars_ = extract_root_vars(content)
        # --bg is in every curated palette.
        assert vars_["--bg"] != "#111"
    # Variants are numbered 1, 2, 3, ...
    vs = [v.version for v in batch.variants]
    assert vs == sorted(vs)


def test_run_palette_sweep_limits_count(out_root):
    _mk_version(out_root, "foo", 1)
    batch = run_palette_sweep("foo", base_version=1, count=3,
                              out_root=str(out_root))
    assert len(batch.variants) <= 3


def test_run_palette_sweep_raises_when_no_root_vars(out_root):
    _mk_version(out_root, "foo", 1, source=SAMPLE_HTML_NO_ROOT)
    with pytest.raises(ValueError) as exc:
        run_palette_sweep("foo", base_version=1,
                          out_root=str(out_root))
    assert "CSS variables" in str(exc.value)


def test_run_palette_sweep_uses_liked_base_when_version_unspecified(out_root):
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 3)
    from src.skills.likes import save_like
    save_like("foo", 1, out_root=str(out_root))
    # No explicit base_version → like should drive base resolution.
    batch = run_palette_sweep("foo", out_root=str(out_root))
    assert batch.base_version == 1


def test_run_palette_sweep_falls_back_to_latest(out_root):
    _mk_version(out_root, "foo", 1)
    _mk_version(out_root, "foo", 4)
    batch = run_palette_sweep("foo", out_root=str(out_root))
    assert batch.base_version == 4


def test_run_palette_sweep_missing_project(out_root):
    with pytest.raises(FileNotFoundError):
        run_palette_sweep("ghost", out_root=str(out_root))


# --- promote ---

def test_promote_variant_creates_new_version_and_pins(out_root):
    _mk_version(out_root, "foo", 1)
    batch = run_palette_sweep("foo", base_version=1, count=3,
                              out_root=str(out_root))
    chosen = batch.variants[1]
    result = promote_variant("foo", batch.batch_id,
                             chosen.version,
                             out_root=str(out_root))
    new_n = result["new_version"]
    assert new_n == 2  # next version after v1
    promoted_file = (out_root / "foo" / f"v{new_n}" / "foo.html")
    assert promoted_file.is_file()
    # Content matches the sweep variant byte-for-byte.
    assert (promoted_file.read_text(encoding="utf-8")
            == Path(chosen.path).read_text(encoding="utf-8"))
    # The promoted version is auto-liked.
    assert result["like"]["base_version"] == f"v{new_n}"


def test_promote_variant_missing(out_root):
    _mk_version(out_root, "foo", 1)
    with pytest.raises(FileNotFoundError):
        promote_variant("foo", "palette-nonexistent", 1,
                        out_root=str(out_root))


def test_load_batch_roundtrip(out_root):
    _mk_version(out_root, "foo", 1)
    batch = run_palette_sweep("foo", base_version=1, count=4,
                              out_root=str(out_root))
    reloaded = load_batch("foo", batch.batch_id,
                          out_root=str(out_root))
    assert reloaded is not None
    assert len(reloaded.variants) == len(batch.variants)


def test_available_palettes_exported():
    palettes = available_palettes()
    assert len(palettes) >= 8
    assert all("name" in p and "values" in p for p in palettes)
