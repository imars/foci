"""Coder-free parameter sweeps (design §2.6).

For values-in-known-slots design iteration — palette, typography,
spacing, radius — the coder is overpowered. Extract CSS custom
properties from the liked/base artifact, substitute each variant's
values into copies of the file, and let the user pick from a thumbnail
grid. Zero LLM calls, zero regression risk; the winner gets promoted
to a first-class version via the existing ``likes`` system so the
next fix turn preserves it.

Sweep output layout::

    out/<slug>/<sub?>/sweeps/<batch_id>/v<M>/<original-filename>

``batch_id`` is a Unix-timestamp string (monotonically increasing,
unique per sweep). Each variant is a self-contained HTML file.

Scope: M1.5 implements *palette* sweeps only. Additional axes
(typography, spacing, radius, shadow) extend the same machinery —
different `_PALETTES`-style table + different variable-name set.
"""
from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from src.skills.slug_resolver import project_dir, versioned_dir


# --- axis definitions ----------------------------------------------

# CSS custom properties the palette axis binds. Artifacts built by
# Loki's coder follow a small convention (see loki-site DESIGN.md)
# where these names hold the theme colours. Missing names are left
# at their original values in each variant — a sweep doesn't forge
# variables that aren't already there.
PALETTE_VARS = ("--bg", "--fg", "--accent", "--muted", "--surface")


@dataclass
class Palette:
    name: str
    values: dict[str, str]  # subset of PALETTE_VARS → colour string


# Curated palettes — intentionally small (~12) so the thumbnail grid
# stays navigable. Mixed light/dark/accent families so one sweep can
# surface meaningfully different directions.
_PALETTES: list[Palette] = [
    Palette("midnight",  {"--bg": "#0d1117", "--fg": "#e6edf3",
                          "--accent": "#58a6ff", "--muted": "#7d8590",
                          "--surface": "#161b22"}),
    Palette("slate",     {"--bg": "#1e293b", "--fg": "#f1f5f9",
                          "--accent": "#38bdf8", "--muted": "#94a3b8",
                          "--surface": "#334155"}),
    Palette("forest",    {"--bg": "#0b1f14", "--fg": "#d4e9dc",
                          "--accent": "#4ade80", "--muted": "#6b8578",
                          "--surface": "#1a3a26"}),
    Palette("ember",     {"--bg": "#1a0e0a", "--fg": "#fde9d6",
                          "--accent": "#f97316", "--muted": "#8a6f5d",
                          "--surface": "#2a1a13"}),
    Palette("amethyst",  {"--bg": "#160d22", "--fg": "#e9e3f5",
                          "--accent": "#a855f7", "--muted": "#7e6e9c",
                          "--surface": "#261a3a"}),
    Palette("solarized", {"--bg": "#fdf6e3", "--fg": "#586e75",
                          "--accent": "#268bd2", "--muted": "#93a1a1",
                          "--surface": "#eee8d5"}),
    Palette("gruvbox",   {"--bg": "#282828", "--fg": "#ebdbb2",
                          "--accent": "#fabd2f", "--muted": "#928374",
                          "--surface": "#3c3836"}),
    Palette("nord",      {"--bg": "#2e3440", "--fg": "#eceff4",
                          "--accent": "#88c0d0", "--muted": "#81a1c1",
                          "--surface": "#3b4252"}),
    Palette("dracula",   {"--bg": "#282a36", "--fg": "#f8f8f2",
                          "--accent": "#bd93f9", "--muted": "#6272a4",
                          "--surface": "#44475a"}),
    Palette("paper",     {"--bg": "#ffffff", "--fg": "#111827",
                          "--accent": "#2563eb", "--muted": "#6b7280",
                          "--surface": "#f3f4f6"}),
    Palette("monokai",   {"--bg": "#272822", "--fg": "#f8f8f2",
                          "--accent": "#a6e22e", "--muted": "#75715e",
                          "--surface": "#3e3d32"}),
    Palette("cobalt",    {"--bg": "#002240", "--fg": "#ffffff",
                          "--accent": "#ffc600", "--muted": "#6b8faf",
                          "--surface": "#193a5a"}),
]


def available_palettes() -> list[dict]:
    """Return a serialisable view of the palette library."""
    return [asdict(p) for p in _PALETTES]


# --- CSS variable extraction ---------------------------------------

_ROOT_RE = re.compile(r":root\s*\{([^}]*)\}", re.DOTALL)
_DECL_RE = re.compile(r"(--[A-Za-z0-9_-]+)\s*:\s*([^;]+);")


def extract_root_vars(source: str) -> dict[str, str]:
    """Extract ``:root { --foo: value; --bar: value; }`` declarations.

    Returns a flat name→value dict. When multiple ``:root`` blocks
    exist (e.g. a light/dark split via ``@media (prefers-color-scheme)``),
    the *first* block wins — it's the most likely default theme.
    Missing ``:root`` block returns an empty dict.
    """
    m = _ROOT_RE.search(source or "")
    if not m:
        return {}
    decls = m.group(1)
    result: dict[str, str] = {}
    for decl_m in _DECL_RE.finditer(decls):
        name = decl_m.group(1).strip()
        value = decl_m.group(2).strip()
        if name and value:
            result[name] = value
    return result


def substitute_root_vars(source: str, updates: dict[str, str]) -> str:
    """Replace matching ``--name: value`` declarations in the first
    ``:root { ... }`` block. Only names already present in the block
    are updated; new variables are NOT added (keeps the output a pure
    substitution over the original set).
    """
    if not updates:
        return source
    m = _ROOT_RE.search(source)
    if not m:
        return source
    original_block = m.group(1)

    def _rewrite(match):
        name = match.group(1).strip()
        old_value = match.group(2).strip()
        new_value = updates.get(name, old_value)
        return f"{name}: {new_value};"

    new_block = _DECL_RE.sub(_rewrite, original_block)
    return source[:m.start(1)] + new_block + source[m.end(1):]


# --- sweep generation ----------------------------------------------

@dataclass
class SweepVariant:
    version: int                 # M: the variant number inside the batch
    palette_name: str
    path: str                    # ``out/<slug>/.../v<M>/<filename>``
    preview_url: str             # absolute-relative URL under /api/output
    values: dict[str, str]


@dataclass
class SweepBatch:
    slug: str
    sub_project: Optional[str]
    batch_id: str
    axis: str
    base_version: int
    base_file: str
    variants: list[SweepVariant]

    def to_json(self) -> dict:
        return {
            "slug": self.slug,
            "sub_project": self.sub_project,
            "batch_id": self.batch_id,
            "axis": self.axis,
            "base_version": self.base_version,
            "base_file": self.base_file,
            "variants": [asdict(v) for v in self.variants],
        }


def _sweeps_dir(slug: str, sub_project: Optional[str],
                batch_id: str, out_root: str) -> Path:
    return Path(project_dir(slug, sub_project, out_root)) / "sweeps" / batch_id


def _sweep_version_dir(slug: str, sub_project: Optional[str],
                       batch_id: str, version: int,
                       out_root: str) -> Path:
    return _sweeps_dir(slug, sub_project, batch_id, out_root) / f"v{version}"


def _preview_url(slug: str, sub_project: Optional[str], batch_id: str,
                 version: int, filename: str) -> str:
    parts = [slug]
    if sub_project:
        parts.append(sub_project)
    parts += ["sweeps", batch_id, f"v{version}", filename]
    return "/api/output/" + "/".join(parts)


def _pick_base(slug: str, sub_project: Optional[str],
               base_version: Optional[int], out_root: str
               ) -> tuple[int, str, str]:
    """Resolve which version + file to sweep from.

    Precedence: explicit ``base_version`` arg > currently-liked version
    > latest. The chosen version dir must contain exactly one HTML
    source file, which is returned as the sweep seed.
    """
    from src.skills.likes import load_like, _cluster_id  # local import
    if base_version is None:
        like = load_like(slug, sub_project, out_root)
        if like is not None and like.base_version.startswith("v"):
            try:
                base_version = int(like.base_version[1:])
            except ValueError:
                base_version = None
    if base_version is None:
        # Fall back to the highest-numbered existing version.
        root = Path(project_dir(slug, sub_project, out_root))
        if not root.is_dir():
            raise FileNotFoundError(
                f"No sweep base: project dir {root} not found")
        candidates: list[int] = []
        for p in root.iterdir():
            if (p.is_dir() and p.name.startswith("v")
                    and p.name[1:].isdigit()):
                candidates.append(int(p.name[1:]))
        if not candidates:
            raise FileNotFoundError(
                f"No sweep base: no versioned dirs under {root}")
        base_version = max(candidates)
    vdir = Path(versioned_dir(slug, sub_project, base_version, out_root))
    if not vdir.is_dir():
        raise FileNotFoundError(f"Base version dir missing: {vdir}")
    html_files = [p for p in vdir.iterdir()
                  if p.is_file() and p.suffix.lower() in (".html", ".htm")]
    if not html_files:
        raise FileNotFoundError(
            f"No .html file in {vdir} — sweeps only support HTML "
            f"artifacts in M1.5")
    # Prefer a file whose basename matches the slug (the canonical
    # shape); otherwise the first html file.
    preferred = [p for p in html_files if p.stem == slug]
    picked = preferred[0] if preferred else html_files[0]
    source = picked.read_text(encoding="utf-8")
    return base_version, picked.name, source


def run_palette_sweep(slug: str,
                      sub_project: Optional[str] = None,
                      base_version: Optional[int] = None,
                      count: Optional[int] = None,
                      out_root: str = "out") -> SweepBatch:
    """Render up to ``count`` palette variants of the base artifact.

    Generates ``out/<slug>/<sub?>/sweeps/<batch_id>/v<M>/<file>`` for
    each palette in ``_PALETTES[:count]`` that shares at least one CSS
    variable with the base. When the base has no ``:root { --… }``
    block at all, raises ``ValueError`` — the caller should surface
    this and either skip or run a one-shot coder hoist first.
    """
    base_v, filename, source = _pick_base(slug, sub_project,
                                          base_version, out_root)
    root_vars = extract_root_vars(source)
    if not root_vars:
        raise ValueError(
            f"Base v{base_v}/{filename} has no :root CSS variables. "
            "Sweep requires hoisting colours into :root first.")
    palettes = _PALETTES[: count] if count else _PALETTES
    # batch_id shape: ``<axis>-<timestamp_ns><rand4>`` — ns resolution
    # plus a 4-char random suffix closes the same-second double-click
    # collision window without making the id unwieldy.
    batch_id = f"palette-{time.time_ns()}{secrets.token_hex(2)}"
    variants: list[SweepVariant] = []
    for idx, palette in enumerate(palettes, start=1):
        # Intersect palette values with the base's actual :root vars —
        # we only substitute names the base already declares. Palettes
        # that share no names with the base are skipped entirely.
        overlap = {k: v for k, v in palette.values.items() if k in root_vars}
        if not overlap:
            continue
        new_source = substitute_root_vars(source, overlap)
        vdir = _sweep_version_dir(slug, sub_project, batch_id, idx, out_root)
        vdir.mkdir(parents=True, exist_ok=True)
        out_path = vdir / filename
        out_path.write_text(new_source, encoding="utf-8")
        variants.append(SweepVariant(
            version=idx,
            palette_name=palette.name,
            path=str(out_path),
            preview_url=_preview_url(slug, sub_project, batch_id,
                                     idx, filename),
            values=overlap,
        ))
    return SweepBatch(
        slug=slug,
        sub_project=sub_project,
        batch_id=batch_id,
        axis="palette",
        base_version=base_v,
        base_file=filename,
        variants=variants,
    )


def load_batch(slug: str,
               batch_id: str,
               sub_project: Optional[str] = None,
               out_root: str = "out") -> Optional[SweepBatch]:
    """Reconstruct a ``SweepBatch`` from disk so the UI can re-fetch
    it after a reload. Returns None when the batch has been swept away.
    """
    bdir = _sweeps_dir(slug, sub_project, batch_id, out_root)
    if not bdir.is_dir():
        return None
    # axis is encoded in the batch_id prefix ("palette-...").
    axis = batch_id.split("-", 1)[0] if "-" in batch_id else "palette"
    variants: list[SweepVariant] = []
    for p in sorted(bdir.iterdir(),
                    key=lambda q: int(q.name[1:]) if q.is_dir()
                    and q.name.startswith("v") and q.name[1:].isdigit()
                    else 1_000_000):
        if not (p.is_dir() and p.name.startswith("v")
                and p.name[1:].isdigit()):
            continue
        n = int(p.name[1:])
        # Find the HTML file in this variant dir.
        html = next((f for f in p.iterdir()
                     if f.is_file() and f.suffix.lower() in (".html", ".htm")),
                    None)
        if html is None:
            continue
        variants.append(SweepVariant(
            version=n,
            palette_name="",        # unavailable after reload (M2: persist meta.json)
            path=str(html),
            preview_url=_preview_url(slug, sub_project, batch_id,
                                     n, html.name),
            values={},
        ))
    if not variants:
        return None
    return SweepBatch(
        slug=slug,
        sub_project=sub_project,
        batch_id=batch_id,
        axis=axis,
        base_version=0,
        base_file=variants[0].path.rsplit("/", 1)[-1],
        variants=variants,
    )


def promote_variant(slug: str,
                    batch_id: str,
                    variant_version: int,
                    sub_project: Optional[str] = None,
                    out_root: str = "out") -> dict:
    """Promote ``sweeps/<batch_id>/v<M>/<file>`` to a first-class
    top-level version ``out/<slug>/<sub?>/v<N+1>/<file>`` and auto-like
    it.

    Returns ``{"new_version": N+1, "like": <Like JSON>}``. Raises
    ``FileNotFoundError`` when the variant doesn't exist. The promoted
    version supersedes ``v_latest`` and becomes the default base for
    the next fix turn via the existing likes machinery.
    """
    from src.skills.likes import save_like  # local import
    from src.skills.slug_resolver import versioned_dir as _vd  # alias

    src_vdir = _sweep_version_dir(slug, sub_project, batch_id,
                                  variant_version, out_root)
    if not src_vdir.is_dir():
        raise FileNotFoundError(f"Variant not found: {src_vdir}")
    html_files = [p for p in src_vdir.iterdir()
                  if p.is_file() and p.suffix.lower() in (".html", ".htm")]
    if not html_files:
        raise FileNotFoundError(
            f"Variant dir has no html: {src_vdir}")

    # Next version under the project.
    project_root = Path(project_dir(slug, sub_project, out_root))
    existing: list[int] = []
    for p in project_root.iterdir():
        if (p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()):
            existing.append(int(p.name[1:]))
    new_n = (max(existing) + 1) if existing else 1

    dst_vdir = Path(_vd(slug, sub_project, new_n, out_root))
    dst_vdir.mkdir(parents=True, exist_ok=True)
    for src_file in html_files:
        (dst_vdir / src_file.name).write_text(
            src_file.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    like = save_like(slug, new_n, sub_project=sub_project,
                     reason=f"promoted from sweep {batch_id} v{variant_version}",
                     out_root=out_root)
    return {"new_version": new_n, "like": like.to_json()}
