"""Executable DSL for ARC rule executors.

A DSL *program* is a list of ops, applied sequentially to the input
grid. Each op is a plain dict with a required "op" key naming the
primitive and an optional "params" dict for its arguments. Primitives
operate on `numpy.ndarray` grids of dtype int64 and return one.

Why a dict and not a flat string list:
  The stagnation detector wants a flat token set for Jaccard overlap
  (see solve_arc_iterative). Programs serialize cleanly into such a
  list via program_tokens(). But rule executors like the tiling one
  need structured per-value rules that don't fit as bare strings, so
  the program itself is a dict and `program_tokens` is a one-way view
  used only as a descriptive hint.

This module is intentionally small and dependency-free (numpy only).
Each primitive is a top-level function `_op_<name>` registered in the
OPS dict at the bottom. Adding a primitive means: write the function,
register it in OPS, add its tokens serialization to _op_tokens.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# An op is {"op": name, "params": {...}}. A program is [op, op, ...].
DslOp = Dict[str, Any]
DslProgram = List[DslOp]


# ---------------------------------------------------------------------------
# Primitives — geometric
# ---------------------------------------------------------------------------

def _op_flip_h(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return np.fliplr(grid)


def _op_flip_v(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return np.flipud(grid)


def _op_rot90(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return np.rot90(grid, k=1)


def _op_rot180(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return np.rot90(grid, k=2)


def _op_rot270(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return np.rot90(grid, k=3)


def _op_transpose(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    return grid.T


def _op_anti_transpose(grid: np.ndarray,
                        params: Dict[str, Any]) -> np.ndarray:
    return np.rot90(np.rot90(grid.T, k=1), k=1)


# ---------------------------------------------------------------------------
# Primitives — gravity
# ---------------------------------------------------------------------------

def _op_gravity(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    direction = params.get("direction")
    h, w = grid.shape
    out = np.zeros_like(grid)
    if direction == "down":
        for c in range(w):
            col = grid[:, c]
            nz = col[col != 0]
            if nz.size:
                out[h - nz.size:, c] = nz
    elif direction == "up":
        for c in range(w):
            col = grid[:, c]
            nz = col[col != 0]
            if nz.size:
                out[:nz.size, c] = nz
    elif direction == "left":
        for r in range(h):
            row = grid[r, :]
            nz = row[row != 0]
            if nz.size:
                out[r, :nz.size] = nz
    elif direction == "right":
        for r in range(h):
            row = grid[r, :]
            nz = row[row != 0]
            if nz.size:
                out[r, w - nz.size:] = nz
    else:
        raise ValueError(f"gravity: unknown direction {direction!r}")
    return out


# ---------------------------------------------------------------------------
# Primitives — ray fill (project seed colors along a direction)
# ---------------------------------------------------------------------------

# Named directions → unit (dy, dx) steps. Accepts orthogonal and diagonal.
_RAY_DIRS: Dict[str, tuple] = {
    "up":         (-1,  0),
    "down":       ( 1,  0),
    "left":       ( 0, -1),
    "right":      ( 0,  1),
    "up_left":    (-1, -1),
    "up_right":   (-1,  1),
    "down_left":  ( 1, -1),
    "down_right": ( 1,  1),
}


def _op_ray_fill(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Project seed cells' colors along `directions` until a barrier.

    For every cell matching `seed_colors` (default: every non-zero cell)
    and every direction in `directions`, step outward from the seed and
    paint each visited cell. The seed cell keeps its own color.

    params:
      directions:  list[str]   — names from {up, down, left, right,
                                up_left, up_right, down_left, down_right}.
                                Required.
      seed_colors: list[int] | None — if given, only these colors emit
                                rays; other cells are inert. Default: all
                                non-zero cells are seeds.
      stop_on:     "nonzero" (default) — the ray stops BEFORE any cell
                                whose current color is non-zero (so it
                                only fills zeros and never overwrites);
                   "boundary"         — the ray runs to the grid edge,
                                overwriting whatever it passes through.
      paint_color: int | None — if given, use this color for every
                                painted cell instead of the seed's color.
      max_steps:   int | None — cap on hops per ray. None = no cap.

    Under "nonzero", barriers are read from the ORIGINAL grid — two
    seeds' rays never block each other mid-paint, so the result is
    order-independent. Under "boundary", later rays may overwrite
    earlier ones; we iterate seeds in row-major order for determinism.
    """
    directions = params.get("directions")
    if not directions:
        raise ValueError("ray_fill: directions required (non-empty list)")
    if not isinstance(directions, list):
        raise ValueError(
            f"ray_fill: directions must be a list, got {type(directions).__name__}")
    steps: List[tuple] = []
    for d in directions:
        if d not in _RAY_DIRS:
            raise ValueError(
                f"ray_fill: unknown direction {d!r}; valid: "
                f"{sorted(_RAY_DIRS)}")
        steps.append(_RAY_DIRS[d])

    seed_colors = params.get("seed_colors")
    if seed_colors is not None:
        seed_colors = {int(c) for c in seed_colors}

    stop_on = params.get("stop_on", "nonzero")
    if stop_on not in ("nonzero", "boundary"):
        raise ValueError(
            f"ray_fill: stop_on must be 'nonzero' or 'boundary', "
            f"got {stop_on!r}")

    paint_color = params.get("paint_color")
    if paint_color is not None:
        paint_color = int(paint_color)

    max_steps = params.get("max_steps")
    if max_steps is not None:
        max_steps = int(max_steps)

    h, w = grid.shape
    out = grid.copy()

    # Collect seed cells up-front (row-major). Using the ORIGINAL grid so
    # newly painted cells don't become seeds themselves.
    seeds: List[tuple] = []
    for y in range(h):
        for x in range(w):
            v = int(grid[y, x])
            if v == 0:
                continue
            if seed_colors is not None and v not in seed_colors:
                continue
            seeds.append((y, x, v))

    for y0, x0, color in seeds:
        for dy, dx in steps:
            y, x = y0 + dy, x0 + dx
            n = 0
            while 0 <= y < h and 0 <= x < w:
                if max_steps is not None and n >= max_steps:
                    break
                # Barrier check reads from the ORIGINAL grid so other
                # seeds' paints don't block this ray — keeps the op
                # order-independent under stop_on=nonzero.
                if stop_on == "nonzero" and int(grid[y, x]) != 0:
                    break
                out[y, x] = color if paint_color is None else paint_color
                y += dy
                x += dx
                n += 1
    return out


# ---------------------------------------------------------------------------
# Primitives — color map
# ---------------------------------------------------------------------------

def _op_color_map(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    mapping: Dict[int, int] = {
        int(k): int(v) for k, v in params.get("mapping", {}).items()
    }
    if not mapping:
        return grid.copy()
    # vectorized remap with pass-through for unseen values
    result = np.vectorize(
        lambda v: mapping.get(int(v), int(v)))(grid)
    return result.astype(np.int64)


# ---------------------------------------------------------------------------
# Primitives — crops
# ---------------------------------------------------------------------------

def _op_crop_fixed(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    y = int(params["y"])
    x = int(params["x"])
    h = int(params["h"])
    w = int(params["w"])
    return grid[y:y + h, x:x + w].copy()


def _op_crop_bbox_nonzero(grid: np.ndarray,
                           params: Dict[str, Any]) -> np.ndarray:
    ys, xs = np.nonzero(grid)
    if ys.size == 0:
        raise ValueError("crop_bbox_nonzero: grid has no non-zero cells")
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return grid[y0:y1 + 1, x0:x1 + 1].copy()


def _op_crop_bbox_color(grid: np.ndarray,
                         params: Dict[str, Any]) -> np.ndarray:
    color = int(params["color"])
    ys, xs = np.where(grid == color)
    if ys.size == 0:
        raise ValueError(
            f"crop_bbox_color: color {color} not present in grid")
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return grid[y0:y1 + 1, x0:x1 + 1].copy()


def _op_crop_bbox_rarest(grid: np.ndarray,
                          params: Dict[str, Any]) -> np.ndarray:
    vals, counts = np.unique(grid, return_counts=True)
    cand = [(int(v), int(c)) for v, c in zip(vals, counts)
            if int(v) != 0]
    if not cand:
        raise ValueError("crop_bbox_rarest: no non-zero colors in grid")
    cand.sort(key=lambda x: (x[1], x[0]))
    color = cand[0][0]
    return _op_crop_bbox_color(
        grid, {"color": color})


# ---------------------------------------------------------------------------
# Primitives — tiling rule executor
# ---------------------------------------------------------------------------

def _connected_components(grid: np.ndarray,
                           connectivity: int = 4
                           ) -> List[Dict[str, Any]]:
    """Return a list of connected components of non-zero cells.

    Each component is a dict with keys:
      color:  the color of the component (single color per component;
              multi-color components are split by color)
      cells:  list of (r, c) tuples
      bbox:   (y0, y1, x0, x1) inclusive bounding box
      size:   number of cells

    connectivity: 4 (rook) or 8 (queen); default 4.
    """
    h, w = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    components: List[Dict[str, Any]] = []
    neighbors_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neighbors_8 = neighbors_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    nbrs = neighbors_8 if connectivity == 8 else neighbors_4

    for r in range(h):
        for c in range(w):
            if visited[r, c] or grid[r, c] == 0:
                continue
            color = int(grid[r, c])
            # BFS for same-color connected region
            stack = [(r, c)]
            cells = []
            while stack:
                y, x = stack.pop()
                if visited[y, x]:
                    continue
                if grid[y, x] != color:
                    continue
                visited[y, x] = True
                cells.append((y, x))
                for dy, dx in nbrs:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                        if grid[ny, nx] == color:
                            stack.append((ny, nx))
            ys = [y for y, _ in cells]
            xs = [x for _, x in cells]
            components.append({
                "color": color,
                "cells": cells,
                "bbox": (min(ys), max(ys), min(xs), max(xs)),
                "size": len(cells),
            })
    return components


def _pick_component(comps: List[Dict[str, Any]],
                     which: str) -> Dict[str, Any]:
    """Select one component by size. Ties broken by (y0, x0) of the bbox
    so selection is deterministic and independent of traversal order."""
    if which == "largest":
        return max(comps, key=lambda c: (c["size"], -c["bbox"][0], -c["bbox"][2]))
    if which == "smallest":
        return min(comps, key=lambda c: (c["size"], c["bbox"][0], c["bbox"][2]))
    raise ValueError(f"component selector: unknown which={which!r}")


def _op_keep_largest_component(grid: np.ndarray,
                                 params: Dict[str, Any]) -> np.ndarray:
    """Keep only one connected non-zero component; zero the rest.

    params:
      connectivity: 4 (default) or 8
      which: "largest" (default) | "smallest" — which CC to keep
    """
    conn = int(params.get("connectivity", 4))
    which = params.get("which", "largest")
    comps = _connected_components(grid, connectivity=conn)
    if not comps:
        return grid.copy()
    chosen = _pick_component(comps, which)
    out = np.zeros_like(grid)
    for (r, c) in chosen["cells"]:
        out[r, c] = chosen["color"]
    return out


def _op_components_frequency_rank(grid: np.ndarray,
                                    params: Dict[str, Any]) -> np.ndarray:
    """Collapse a grid of many components into a 1D vector listing the
    non-background colors by descending component count.

    The "background" color is the one with the most components in the
    grid (in a grid full of repeating 2-cell pieces of several colors,
    this is the color that appears in most of those pieces). The
    output is all other colors, sorted by component count descending
    (most-common rare color first), emitted as N×1 or 1×N.

    params:
      connectivity: 4 (default) or 8
      orientation:  "col" (default) → output is N×1
                    "row" → output is 1×N

    Raises ValueError if there is no unique most-common color or
    fewer than 1 non-background color.
    """
    conn = int(params.get("connectivity", 4))
    orientation = params.get("orientation", "col")
    comps = _connected_components(grid, connectivity=conn)
    if not comps:
        raise ValueError("components_frequency_rank: no components")
    from collections import Counter
    counts = Counter(c["color"] for c in comps)
    max_count = max(counts.values())
    top = [c for c, n in counts.items() if n == max_count]
    if len(top) != 1:
        raise ValueError(
            f"components_frequency_rank: multiple colors tied for most "
            f"components ({sorted(top)} with {max_count} each)")
    bg = top[0]
    # Sort non-bg colors by count desc, tiebreak by color asc
    others = sorted(
        [c for c in counts if c != bg],
        key=lambda c: (-counts[c], c),
    )
    if not others:
        raise ValueError(
            "components_frequency_rank: only one color present")
    if orientation == "col":
        return np.array([[c] for c in others], dtype=np.int64)
    if orientation == "row":
        return np.array([others], dtype=np.int64)
    raise ValueError(
        f"components_frequency_rank: unknown orientation {orientation!r}")


def _normalized_shape(cells):
    """Return a hashable canonical shape: cells shifted so (0,0) is
    the top-left corner of the bounding box."""
    y0 = min(y for y, _ in cells)
    x0 = min(x for _, x in cells)
    return frozenset((y - y0, x - x0) for y, x in cells)


def _op_block_corner_ray(grid: np.ndarray,
                           params: Dict[str, Any]) -> np.ndarray:
    """Each solid rectangular block of a known color emits a diagonal
    ray of that color from one of its corners.

    params:
      block_h: block height (default 2)
      block_w: block width (default 2)
      emissions: dict mapping color (int) to [corner, dy, dx] where
        - corner ∈ {"tl", "tr", "bl", "br"} — which block corner the
          ray starts from
        - dy ∈ {-1, +1} — row step per ray cell
        - dx ∈ {-1, +1} — column step per ray cell
      The ray extends until it leaves the grid (exclusive of the
      block itself).

    Each solid (block_h × block_w) block of one of the listed colors
    gets its ray drawn; the original block is preserved. Other cells
    are untouched.
    """
    bh = int(params.get("block_h", 2))
    bw = int(params.get("block_w", 2))
    emissions = params.get("emissions") or {}
    if not emissions:
        raise ValueError("block_corner_ray: empty emissions mapping")
    h, w = grid.shape
    out = grid.copy()
    # Find solid bh×bw blocks for each color in emissions
    for color_key, spec in emissions.items():
        color = int(color_key)
        corner, dy, dx = spec
        # Scan every top-left position (y, x)
        for y in range(h - bh + 1):
            for x in range(w - bw + 1):
                patch = grid[y:y + bh, x:x + bw]
                if not (patch == color).all():
                    continue
                # Determine launch cell
                if corner == "tl":
                    start_y, start_x = y, x
                elif corner == "tr":
                    start_y, start_x = y, x + bw - 1
                elif corner == "bl":
                    start_y, start_x = y + bh - 1, x
                elif corner == "br":
                    start_y, start_x = y + bh - 1, x + bw - 1
                else:
                    raise ValueError(
                        f"block_corner_ray: unknown corner {corner!r}")
                # Walk the ray from the cell ADJACENT to the launch
                # corner (exclusive of the block itself).
                ry, rx = start_y + dy, start_x + dx
                while 0 <= ry < h and 0 <= rx < w:
                    out[ry, rx] = color
                    ry += dy
                    rx += dx
    return out


def _op_seed_ray_fill(grid: np.ndarray,
                        params: Dict[str, Any]) -> np.ndarray:
    """Each selected seed cell emits rays of its color in given
    directions until a stop condition.

    Generalization of block_corner_ray to single cells:
      - block_corner_ray requires rectangular solid blocks; here a
        "seed" is any single cell satisfying the selector below.
      - rays are (dy, dx) vectors; cardinal and diagonal both work.
        Multiple rays fire simultaneously from each seed.
      - propagation stops at grid boundary, or (optionally) when the
        ray hits another non-zero cell in the ORIGINAL input.

    params:
      rays: list of [dy, dx] pairs. Each pair is applied from every
        seed as (y + k*dy, x + k*dx) for k=1,2,... until stop.
      seeds: "all_nonzero" (default) | "singletons" | "color:<int>"
        - all_nonzero: every cell with value != 0 is a seed
        - singletons: only size-1 connected components are seeds
          (4-connectivity)
        - color:N: only cells with value == N are seeds
      stop_at: "boundary" (default) | "nonzero"
        - boundary: ray walks until it leaves the grid
        - nonzero: ray stops one step before a non-zero cell in the
          original input (excluding other seeds to avoid self-stop)
      preserve_seeds: bool (default True) — keep original seed cells
        in the output. False lets ray-fill overwrite the seeds (rare;
        useful when the seed is encoded differently than the rays).

    Shape contract: same-shape input → output. Ops with overlapping
    rays from different-colored seeds have first-write-wins behavior
    (deterministic iteration order).

    Raises ValueError on unknown selector/stop string or empty rays.
    """
    rays = params.get("rays") or []
    if not rays:
        raise ValueError("seed_ray_fill: empty rays list")
    seeds_mode = params.get("seeds", "all_nonzero")
    stop_at = params.get("stop_at", "boundary")
    preserve_seeds = bool(params.get("preserve_seeds", True))

    h, w = grid.shape
    # Resolve seed cells -> list of (y, x) in a stable order
    if seeds_mode == "all_nonzero":
        ys, xs = np.where(grid != 0)
        seed_cells = list(zip(ys.tolist(), xs.tolist()))
    elif seeds_mode == "singletons":
        comps = _connected_components(grid, connectivity=4)
        seed_cells = [c["cells"][0] for c in comps if c["size"] == 1]
    elif isinstance(seeds_mode, str) and seeds_mode.startswith("color:"):
        try:
            target = int(seeds_mode.split(":", 1)[1])
        except (ValueError, IndexError):
            raise ValueError(
                f"seed_ray_fill: bad seeds selector {seeds_mode!r}")
        ys, xs = np.where(grid == target)
        seed_cells = list(zip(ys.tolist(), xs.tolist()))
    else:
        raise ValueError(
            f"seed_ray_fill: unknown seeds selector {seeds_mode!r}")

    if stop_at not in ("boundary", "nonzero"):
        raise ValueError(
            f"seed_ray_fill: unknown stop_at {stop_at!r}")

    out = grid.copy()
    # Pre-compute a mask of "original non-zero cells excluding seeds"
    # so nonzero-stop doesn't bounce off the seeds themselves.
    if stop_at == "nonzero":
        nonseed_mask = (grid != 0)
        for (sy, sx) in seed_cells:
            nonseed_mask[sy, sx] = False

    for (sy, sx) in seed_cells:
        color = int(grid[sy, sx])
        for ray in rays:
            if len(ray) != 2:
                raise ValueError(
                    f"seed_ray_fill: ray {ray!r} must be [dy, dx]")
            dy, dx = int(ray[0]), int(ray[1])
            if dy == 0 and dx == 0:
                raise ValueError(
                    "seed_ray_fill: [0, 0] ray has no direction")
            ry, rx = sy + dy, sx + dx
            while 0 <= ry < h and 0 <= rx < w:
                if stop_at == "nonzero" and nonseed_mask[ry, rx]:
                    break
                out[ry, rx] = color
                ry += dy
                rx += dx

    if not preserve_seeds:
        for (sy, sx) in seed_cells:
            out[sy, sx] = 0

    return out


def _op_shape_match_recolor(grid: np.ndarray,
                              params: Dict[str, Any]) -> np.ndarray:
    """Recolor background-color components that shape-match a template.

    Setup: one color in the grid has many components (the
    "background"); other colors are "templates" (usually unique).
    Each background-color component whose normalized shape equals a
    template's normalized shape is recolored to that template's
    color. Components that don't match any template are kept.

    params:
      connectivity: 4 (default) or 8
      background_color: (optional) int — the color to treat as
        default/background. If absent, inferred as the color with
        the most components.

    Raises ValueError if no unique background can be inferred or if
    there are no templates.
    """
    conn = int(params.get("connectivity", 4))
    comps = _connected_components(grid, connectivity=conn)
    if not comps:
        raise ValueError("shape_match_recolor: no components")

    from collections import Counter
    counts = Counter(c["color"] for c in comps)

    bg = params.get("background_color")
    if bg is None:
        max_count = max(counts.values())
        top = [c for c, n in counts.items() if n == max_count]
        if len(top) != 1:
            raise ValueError(
                f"shape_match_recolor: multiple colors tied for "
                f"most components ({sorted(top)} with {max_count} each)")
        bg = top[0]
    bg = int(bg)

    template_shapes = {}  # normalized_shape → template_color
    for c in comps:
        if c["color"] == bg:
            continue
        shape = _normalized_shape(c["cells"])
        if shape in template_shapes and template_shapes[shape] != c["color"]:
            # Two templates share a shape but are different colors —
            # ambiguous; refuse rather than pick arbitrarily.
            raise ValueError(
                f"shape_match_recolor: ambiguous templates — "
                f"shape shared by colors "
                f"{template_shapes[shape]} and {c['color']}")
        template_shapes[shape] = c["color"]
    if not template_shapes:
        raise ValueError("shape_match_recolor: no templates")

    out = grid.copy()
    for c in comps:
        if c["color"] != bg:
            continue
        shape = _normalized_shape(c["cells"])
        if shape in template_shapes:
            new_color = int(template_shapes[shape])
            for (r, col) in c["cells"]:
                out[r, col] = new_color
    return out


def _op_crop_to_marker_adjacent(grid: np.ndarray,
                                  params: Dict[str, Any]) -> np.ndarray:
    """Crop to the bounding box of the component adjacent to a marker.

    The grid has one or more cells of a "marker" color that sit next
    to exactly one multi-cell component (of a different color). The
    op returns that component cropped to its bbox; the marker itself
    is excluded from the output.

    params:
      marker_color: int — the color of the marker cells
      connectivity: 4 (default) or 8 — used for both CCs AND adjacency

    Raises ValueError if the marker color is not present, if no
    marker cell is adjacent to any multi-cell component, or if
    multiple distinct components are adjacent.
    """
    marker_color = int(params.get("marker_color"))
    conn = int(params.get("connectivity", 4))
    h, w = grid.shape
    marker_cells = list(zip(*np.where(grid == marker_color)))
    if not marker_cells:
        raise ValueError(
            f"crop_to_marker_adjacent: marker color {marker_color} absent")
    # Components of the non-marker, non-zero cells. Zero out the marker
    # first so the marker cells don't merge into the component.
    masked = grid.copy()
    masked[grid == marker_color] = 0
    comps = _connected_components(masked, connectivity=conn)
    if not comps:
        raise ValueError(
            "crop_to_marker_adjacent: no non-marker components")
    # Adjacency: a component is adjacent to the marker if any of its
    # cells is a neighbor of a marker cell.
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn == 8:
        nbrs = nbrs + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    marker_set = set(marker_cells)
    adj_indices = set()
    for i, comp in enumerate(comps):
        for (r, c) in comp["cells"]:
            for dy, dx in nbrs:
                if (r + dy, c + dx) in marker_set:
                    adj_indices.add(i)
                    break
            else:
                continue
            break
    if len(adj_indices) != 1:
        raise ValueError(
            f"crop_to_marker_adjacent: {len(adj_indices)} components "
            f"adjacent to marker (need exactly 1)")
    comp = comps[next(iter(adj_indices))]
    y0, y1, x0, x1 = comp["bbox"]
    return masked[y0:y1 + 1, x0:x1 + 1].copy()


def _op_seed_recolor(grid: np.ndarray,
                       params: Dict[str, Any]) -> np.ndarray:
    """Recolor each large connected component to the color of a
    matching "seed" singleton cell.

    Setup: the grid has some singleton components (size=1) acting as
    seeds, all lying on one row (all share y0) or one column (all
    share x0). Other components ("large", size>1) are recolored to
    the color of the seed whose column (if seeds share y0) or row
    (if seeds share x0) falls within the large component's bbox.

    Seeds are preserved. Large components that don't get a unique
    seed match are left unchanged.

    params:
      connectivity: 4 (default) or 8

    Raises ValueError if there are no seeds, if seeds don't share
    one axis, or if any large component overlaps multiple seeds.
    """
    conn = int(params.get("connectivity", 4))
    comps = _connected_components(grid, connectivity=conn)
    seeds = [c for c in comps if c["size"] == 1]
    large = [c for c in comps if c["size"] > 1]
    if len(seeds) < 2:
        raise ValueError("seed_recolor: fewer than 2 seeds")
    if not large:
        raise ValueError("seed_recolor: no large components to recolor")

    seed_ys = {s["bbox"][0] for s in seeds}
    seed_xs = {s["bbox"][2] for s in seeds}
    if len(seed_ys) == 1:
        axis = "col"       # seeds on a horizontal line; match by column
    elif len(seed_xs) == 1:
        axis = "row"       # seeds on a vertical line; match by row
    else:
        raise ValueError(
            f"seed_recolor: seeds don't share an axis "
            f"(y0s {sorted(seed_ys)}, x0s {sorted(seed_xs)})")

    out = grid.copy()
    for lc in large:
        y0, y1, x0, x1 = lc["bbox"]
        if axis == "col":
            matches = [s for s in seeds if x0 <= s["bbox"][2] <= x1]
        else:  # row
            matches = [s for s in seeds if y0 <= s["bbox"][0] <= y1]
        if len(matches) != 1:
            raise ValueError(
                f"seed_recolor: large component at bbox "
                f"({y0},{y1},{x0},{x1}) matched {len(matches)} seeds")
        new_color = matches[0]["color"]
        for (r, c) in lc["cells"]:
            out[r, c] = new_color
    return out


def _op_components_serialize(grid: np.ndarray,
                               params: Dict[str, Any]) -> np.ndarray:
    """Collapse a spatial line of components into a 1D vector of colors.

    The axis is auto-detected per-grid:
      - all components share y0 → horizontal arrangement; output is
        1×N with colors sorted by x0 (left-to-right)
      - all components share x0 → vertical arrangement; output is
        N×1 with colors sorted by y0 (top-to-bottom)
      - when both hold (single component OR colinear both ways), the
        explicit `axis` param disambiguates (default: "x")

    params:
      connectivity: 4 (default) or 8
      axis:         "x" | "y" — used only to disambiguate when both
                    layouts hold; otherwise the grid dictates the axis

    Raises ValueError if the components don't form a single-axis line.
    """
    conn = int(params.get("connectivity", 4))
    preferred = params.get("axis", "x")
    comps = _connected_components(grid, connectivity=conn)
    if not comps:
        raise ValueError("components_serialize: no components")

    ys = {c["bbox"][0] for c in comps}
    xs = {c["bbox"][2] for c in comps}
    horiz = len(ys) == 1  # all share y0
    vert = len(xs) == 1   # all share x0

    if horiz and vert and preferred == "x":
        axis = "x"
    elif horiz and vert:
        axis = preferred
    elif horiz:
        axis = "x"
    elif vert:
        axis = "y"
    else:
        raise ValueError(
            f"components_serialize: components don't line up on one "
            f"axis (y0 values {sorted(ys)}, x0 values {sorted(xs)})")

    if axis == "x":
        comps_sorted = sorted(comps, key=lambda c: c["bbox"][2])
        return np.array([[c["color"] for c in comps_sorted]],
                        dtype=np.int64)
    # axis == "y"
    comps_sorted = sorted(comps, key=lambda c: c["bbox"][0])
    return np.array([[c["color"]] for c in comps_sorted], dtype=np.int64)


def _op_crop_to_largest_component(grid: np.ndarray,
                                    params: Dict[str, Any]) -> np.ndarray:
    """Crop to the bounding box of one connected component.

    params:
      connectivity: 4 (default) or 8
      which: "largest" (default) | "smallest" — which CC to crop to
    """
    conn = int(params.get("connectivity", 4))
    which = params.get("which", "largest")
    comps = _connected_components(grid, connectivity=conn)
    if not comps:
        raise ValueError(f"crop_to_{which}_component: no components")
    chosen = _pick_component(comps, which)
    y0, y1, x0, x1 = chosen["bbox"]
    return grid[y0:y1 + 1, x0:x1 + 1].copy()


def _op_periodic_fill(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Fill zeros in a periodically-patterned grid.

    params (all optional — period auto-detected from the grid's
    non-zero cells if not supplied):
      period_h: integer vertical period
      period_w: integer horizontal period

    Auto-detection: finds the smallest (ph, pw) such that
    grid[r, c] == grid[r+ph, c+pw] wherever both indices are in
    bounds and both cells are non-zero. For each zero cell (r, c),
    scans the periodic lattice for a non-zero neighbor and uses the
    first value found.

    Captures the family "grid is a tiled pattern with some cells
    missing; fill the missing cells from the pattern" even when
    each puzzle has a different period — the per-grid detection
    handles it.
    """
    h, w = grid.shape
    ph = int(params.get("period_h", 0)) or 0
    pw = int(params.get("period_w", 0)) or 0

    # Separable period detection: smallest row_period such that
    # grid[r, c] == grid[r + row_period, c] wherever both are
    # non-zero, and analogously for col_period. This captures the
    # true tile-repetition structure that diagonal (ph, pw) can miss.
    if ph <= 0:
        for try_ph in range(2, h + 1):
            ok = True
            for r in range(h - try_ph):
                if not ok:
                    break
                for c in range(w):
                    a, b = grid[r, c], grid[r + try_ph, c]
                    if a != 0 and b != 0 and a != b:
                        ok = False
                        break
            if ok:
                ph = try_ph
                break
    if pw <= 0:
        for try_pw in range(2, w + 1):
            ok = True
            for r in range(h):
                if not ok:
                    break
                for c in range(w - try_pw):
                    a, b = grid[r, c], grid[r, c + try_pw]
                    if a != 0 and b != 0 and a != b:
                        ok = False
                        break
            if ok:
                pw = try_pw
                break

    if ph <= 0 or pw <= 0:
        return grid.copy()

    out = grid.copy()
    for r in range(h):
        for c in range(w):
            if out[r, c] != 0:
                continue
            found = False
            # Scan the (row_period × col_period) rectangular lattice
            for kr in range(-(r // ph) - 1, (h - r) // ph + 2):
                for kc in range(-(c // pw) - 1, (w - c) // pw + 2):
                    rr = r + kr * ph
                    cc = c + kc * pw
                    if 0 <= rr < h and 0 <= cc < w and grid[rr, cc] != 0:
                        out[r, c] = grid[rr, cc]
                        found = True
                        break
                if found:
                    break
    return out


def _op_split_merge(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Split the grid along an axis, combine the halves pixel-wise, recolor.

    params:
      axis:      "h" (split by width, halves are left|right)
                 "v" (split by height, halves are top|bottom)
      operator:  "or" | "and" | "xor" — combines the non-zero masks of
                 the two halves pixel by pixel
      output_color: the color to paint "true" cells in the result; "false"
                 cells become 0
      marker_color: (optional int) if set, split around the unique
                 row/column of this color instead of in the middle.
                 For axis='v' the divider is a full row; for axis='h'
                 a full column. The divider itself is dropped from
                 the output. Requires exactly one such full-color
                 line in the grid.

    The output shape is the shape of one half. Raises ValueError if
    the grid can't be cleanly split along the requested axis.
    """
    axis = params.get("axis")
    op = params.get("operator")
    color = int(params.get("output_color", 1))
    marker_color = params.get("marker_color")
    h, w = grid.shape
    if axis == "h":
        if marker_color is not None:
            mcol = None
            for c in range(w):
                if (grid[:, c] == int(marker_color)).all():
                    if mcol is not None:
                        raise ValueError(
                            f"split_merge marker_color={marker_color}: "
                            f"multiple candidate columns")
                    mcol = c
            if mcol is None:
                raise ValueError(
                    f"split_merge marker_color={marker_color}: not found")
            left = grid[:, :mcol]
            right = grid[:, mcol + 1:]
            if left.shape[1] != right.shape[1]:
                raise ValueError(
                    f"split_merge marker h: uneven halves "
                    f"{left.shape[1]} vs {right.shape[1]}")
        else:
            if w % 2 != 0:
                raise ValueError(f"split_merge h: odd width {w}")
            half = w // 2
            left = grid[:, :half]
            right = grid[:, half:]
    elif axis == "v":
        if marker_color is not None:
            mrow = None
            for r in range(h):
                if (grid[r, :] == int(marker_color)).all():
                    if mrow is not None:
                        raise ValueError(
                            f"split_merge marker_color={marker_color}: "
                            f"multiple candidate rows")
                    mrow = r
            if mrow is None:
                raise ValueError(
                    f"split_merge marker_color={marker_color}: not found")
            left = grid[:mrow, :]
            right = grid[mrow + 1:, :]
            if left.shape[0] != right.shape[0]:
                raise ValueError(
                    f"split_merge marker v: uneven halves "
                    f"{left.shape[0]} vs {right.shape[0]}")
        else:
            if h % 2 != 0:
                raise ValueError(f"split_merge v: odd height {h}")
            half = h // 2
            left = grid[:half, :]
            right = grid[half:, :]
    else:
        raise ValueError(f"split_merge: unknown axis {axis!r}")
    m_left = left != 0
    m_right = right != 0
    if op == "or":
        mask = m_left | m_right
    elif op == "and":
        mask = m_left & m_right
    elif op == "xor":
        mask = m_left ^ m_right
    else:
        raise ValueError(f"split_merge: unknown operator {op!r}")
    out = np.zeros_like(left)
    out[mask] = color
    return out


def _op_tile_map(grid: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    fh = int(params["fh"])
    fw = int(params["fw"])
    # rules: Dict[int, Tuple[str, Optional[Tuple]]]
    rules = params.get("rules", {})
    sh, sw = grid.shape
    out = np.zeros((sh * fh, sw * fw), dtype=np.int64)
    for r in range(sh):
        for c in range(sw):
            val = int(grid[r, c])
            rule = rules.get(val)
            if rule is None:
                continue  # leave zeros
            rule_type = rule[0]
            rule_data = rule[1] if len(rule) > 1 else None
            if rule_type == "zero":
                pass
            elif rule_type == "copy_input":
                out[r * fh:(r + 1) * fh,
                    c * fw:(c + 1) * fw] = grid
            elif rule_type == "constant":
                sub = np.array(rule_data, dtype=np.int64).reshape(fh, fw)
                out[r * fh:(r + 1) * fh,
                    c * fw:(c + 1) * fw] = sub
            else:
                raise ValueError(
                    f"tile_map: unknown rule_type {rule_type!r}")
    return out




def _op_fill_zero_row_col(grid, params):
    import numpy as np
    result = grid.copy().astype(np.int64)
    color = params.get('color', 2)
    
    # Find and fill all zero rows
    zero_rows = np.where(np.all(grid == 0, axis=1))[0]
    for row in zero_rows:
        result[row, :] = color
    
    # Find and fill all zero columns
    zero_cols = np.where(np.all(grid == 0, axis=0))[0]
    for col in zero_cols:
        result[:, col] = color
    
    return result



def _op_inner_border_fill(grid, params):
    import numpy as np
    min_width = params.get('min_width', 3)
    min_height = params.get('min_height', 3)
    border_color = params.get('border_color', 8)
    
    output = grid.copy().astype(np.int64)
    h, w = grid.shape
    
    # Find connected components of non-zero colors
    visited = np.zeros_like(grid, dtype=bool)
    
    for i in range(h):
        for j in range(w):
            if grid[i, j] != 0 and not visited[i, j]:
                # Find bounding box of this region
                color = grid[i, j]
                stack = [(i, j)]
                visited[i, j] = True
                min_i, max_i = i, i
                min_j, max_j = j, j
                
                while stack:
                    ci, cj = stack.pop()
                    min_i = min(min_i, ci)
                    max_i = max(max_i, ci)
                    min_j = min(min_j, cj)
                    max_j = max(max_j, cj)
                    
                    for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < h and 0 <= nj < w and not visited[ni, nj] and grid[ni, nj] == color:
                            visited[ni, nj] = True
                            stack.append((ni, nj))
                
                # Check if region meets minimum size requirements
                region_width = max_j - min_j + 1
                region_height = max_i - min_i + 1
                
                if region_width >= min_width and region_height >= min_height:
                    # Add inner border (skip if region is too small for border)
                    if region_width > 2 and region_height > 2:
                        for y in range(min_i + 1, max_i):
                            for x in range(min_j + 1, max_j):
                                # Only fill if not on the outer edge
                                if y > min_i and y < max_i and x > min_j and x < max_j:
                                    output[y, x] = border_color
    
    return output



def _op_connect_markers(grid, params):
    import numpy as np
    output = grid.copy().astype(np.int64)
    markers = np.argwhere(grid == 8)
    
    # Check horizontal alignment (same row)
    rows = np.unique(markers[:, 0])
    for r in rows:
        row_markers = markers[markers[:, 0] == r]
        cols = row_markers[:, 1]
        if len(cols) >= 2:
            cols_sorted = np.sort(cols)
            for i in range(len(cols_sorted) - 1):
                c1, c2 = cols_sorted[i], cols_sorted[i+1]
                output[r, c1+1:c2] = 3
    
    # Check vertical alignment (same column)
    cols = np.unique(markers[:, 1])
    for c in cols:
        col_markers = markers[markers[:, 1] == c]
        rows = col_markers[:, 0]
        if len(rows) >= 2:
            rows_sorted = np.sort(rows)
            for i in range(len(rows_sorted) - 1):
                r1, r2 = rows_sorted[i], rows_sorted[i+1]
                output[r1+1:r2, c] = 3
    
    return output



def _op_mirror_top_blocks_to_bottom(grid, params):
    import numpy as np
    import scipy.ndimage
    
    # Find non-zero rows
    non_zero_rows = np.any(grid != 0, axis=1)
    
    # Label connected non-zero row blocks
    labeled, num_blocks = scipy.ndimage.label(non_zero_rows)
    
    # If no blocks found, return original grid
    if num_blocks == 0:
        return grid
    
    # Get the top block (first labeled block)
    top_block_mask = labeled == 1
    
    # Extract the top block rows
    top_block_indices = np.where(top_block_mask)[0]
    top_block = grid[top_block_mask]
    
    # Create output grid
    result = grid.copy()
    
    # Place the top block at the bottom in reverse order
    bottom_start = grid.shape[0] - len(top_block_indices)
    result[bottom_start:bottom_start + len(top_block_indices)] = top_block[::-1]
    
    return result.astype(np.int64)



def _op_place_gap_markers_below(grid, params):
    import numpy as np
    import scipy.ndimage as nd
    
    output = grid.copy().astype(np.int64)
    h, w = grid.shape
    
    # Get all colors except background (0) and marker color (4)
    colors = np.unique(grid)
    colors = colors[(colors != 0) & (colors != 4)]
    
    for color in colors:
        mask = (grid == color)
        labeled, num_components = nd.label(mask)
        
        for comp_label in range(1, num_components + 1):
            comp_mask = (labeled == comp_label)
            
            # Find the bounding box of the component
            slices = nd.find_objects(comp_mask)[0]
            comp_rows = slices[0]
            comp_cols = slices[1]
            
            # For each column in the component, check for gaps (holes)
            for col in range(comp_cols.start, comp_cols.stop):
                col_data = comp_mask[comp_rows, col]
                if np.any(col_data == 0):  # There is a gap in this column
                    # Place marker at the bottom of the grid in this column
                    output[-1, col] = 4
    
    return output



def _op_split_region_corner_colors(grid, params):
    import numpy as np
    from scipy.ndimage import label
    
    # Find all contiguous zero rows (splits)
    zero_rows = np.all(grid == 0, axis=1)
    if not np.any(zero_rows):
        return np.zeros((0, 0), dtype=np.int64)
    
    # Find start and end of each contiguous zero block
    zero_diff = np.diff(zero_rows.astype(int), prepend=0, append=0)
    starts = np.where(zero_diff == 1)[0]
    ends = np.where(zero_diff == -1)[0]
    splits = list(zip(starts, ends))
    
    # If no splits, return empty
    if len(splits) == 0:
        return np.zeros((0, 0), dtype=np.int64)
    
    # Split grid into regions
    regions = []
    prev_end = 0
    for s, e in splits:
        if s > prev_end:
            regions.append(grid[prev_end:s, :])
        prev_end = e
    if prev_end < grid.shape[0]:
        regions.append(grid[prev_end:, :])
    
    # For each region, get top-left corner colors of connected components
    all_region_colors = []
    for region in regions:
        mask = region != 0
        labeled, num_features = label(mask, structure=np.ones((3, 3)))
        colors = []
        for i in range(1, num_features + 1):
            region_mask = labeled == i
            rows, cols = np.where(region_mask)
            if len(rows) == 0:
                continue
            min_row = np.min(rows)
            min_cols = cols[rows == min_row]
            corner_col = np.min(min_cols) if len(min_cols) > 0 else np.min(cols)
            color = region[min_row, corner_col]
            colors.append(color)
        all_region_colors.append(colors)
    
    # Find the minimum number of components across regions
    min_components = min([len(colors) for colors in all_region_colors]) if all_region_colors else 0
    if min_components == 0:
        return np.zeros((len(regions), 0), dtype=np.int64)
    
    # Build result: each row is a region, each column is a component
    result = np.array([colors[:min_components] for colors in all_region_colors], dtype=np.int64)
    return result



def _op_block_corner_markers(grid, params):
    import numpy as np
    from scipy import ndimage
    
    target_color = params.get('target_color', 5)
    marker_colors = params.get('marker_colors', [1, 2, 3, 4])
    dilation_steps = params.get('dilation_steps', 1)
    
    # Create a mask for the target color
    mask = (grid == target_color).astype(np.int64)
    
    # Label connected components
    labeled, num_features = ndimage.label(mask)
    
    # Initialize output grid
    output = grid.copy().astype(np.int64)
    
    # For each component, check if it is a 2x2 block
    for i in range(1, num_features + 1):
        component_mask = (labeled == i)
        if np.sum(component_mask) != 4:
            continue
        
        # Get bounding box
        slices = ndimage.find_objects(component_mask)[0]
        r_start, r_end = slices[0].start, slices[0].stop
        c_start, c_end = slices[1].start, slices[1].stop
        
        # Check if it's exactly 2x2
        if (r_end - r_start != 2) or (c_end - c_start != 2):
            continue
        
        # Dilate the component mask
        dilated = ndimage.binary_dilation(component_mask, iterations=dilation_steps)
        
        # Get the corners of the dilated region
        corners = [
            (r_start - dilation_steps, c_start - dilation_steps),  # top-left
            (r_start - dilation_steps, c_end + dilation_steps - 1),  # top-right
            (r_end + dilation_steps - 1, c_start - dilation_steps),  # bottom-left
            (r_end + dilation_steps - 1, c_end + dilation_steps - 1)   # bottom-right
        ]
        
        # Place markers only if the corner is within grid bounds and currently empty
        for idx, (r, c) in enumerate(corners):
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and output[r, c] == 0:
                output[r, c] = marker_colors[idx]
    
    return output



def _op_extract_color_bbox_and_fill_down(grid, params):
    import numpy as np
    # Create mask for all non-background cells (non-1)
    mask = grid != 1
    if not np.any(mask):
        return np.zeros((0, 0), dtype=np.int64)
    
    # Get bounding box coordinates
    coords = np.argwhere(mask)
    r_min, c_min = coords.min(axis=0)
    r_max, c_max = coords.max(axis=0)
    bbox = grid[r_min:r_max+1, c_min:c_max+1]
    
    result = np.zeros_like(bbox)
    
    # Process each column
    for j in range(bbox.shape[1]):
        col = bbox[:, j]
        colored_indices = np.where(col != 1)[0]
        
        if len(colored_indices) > 0:
            # Fill from each colored cell downward until next colored cell or original background
            for i in range(len(colored_indices)):
                start_idx = colored_indices[i]
                color = col[start_idx]
                
                # Find the next non-background cell OR original background (1)
                end_idx = len(col)
                for k in range(start_idx + 1, len(col)):
                    if col[k] != 1 or grid[r_min + k, c_min + j] == 1:
                        end_idx = k
                        break
                
                # Fill the segment
                result[start_idx:end_idx, j] = color
    
    return result.astype(np.int64)



def _op_vertical_symmetric_tile(grid, params):
    import numpy as np
    
    # Find the bounding box of non-zero elements
    non_zero = np.nonzero(grid)
    if len(non_zero[0]) == 0:
        return grid
    min_row, max_row = np.min(non_zero[0]), np.max(non_zero[0])
    min_col, max_col = np.min(non_zero[1]), np.max(non_zero[1])
    
    # Crop to the bounding box
    content = grid[min_row:max_row+1, min_col:max_col+1]
    
    # Create the mirrored version (flip vertically)
    mirrored = np.flipud(content)
    
    # Build the symmetric pattern: mirrored + original
    pattern = np.vstack([mirrored, content])
    pattern_height = pattern.shape[0]
    
    # Calculate the starting position - align so original content stays in place
    # The pattern starts at min_row - mirrored_height
    start_row = min_row - mirrored.shape[0]
    
    # Create result grid
    result = np.zeros_like(grid)
    h, w = grid.shape
    
    # Tile the pattern vertically to cover the entire grid
    for row in range(h):
        # Calculate which row in the pattern corresponds to this grid row
        pattern_row_index = (row - start_row) % pattern_height
        
        # Only copy if we're within the pattern's column range
        if min_col + pattern.shape[1] <= w:
            result[row, min_col:min_col + pattern.shape[1]] = pattern[pattern_row_index]
    
    return result.astype(np.int64)



def _op_place_3x3_blocks_around_markers(grid: np.ndarray, params: dict) -> np.ndarray:
    import numpy as np
    output = np.zeros_like(grid)
    markers = (grid != 0).astype(np.int64)
    
    for y, x in zip(*np.where(markers)):
        y0 = max(0, y - 1)
        y1 = min(grid.shape[0], y + 2)
        x0 = max(0, x - 1)
        x1 = min(grid.shape[1], x + 2)
        output[y0:y1, x0:x1] = 1
    
    return output.astype(np.int64)

# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

OPS: Dict[str, Callable[[np.ndarray, Dict[str, Any]], np.ndarray]] = {
    # geometric
    "flip_h": _op_flip_h,
    "flip_v": _op_flip_v,
    "rot90": _op_rot90,
    "rot180": _op_rot180,
    "rot270": _op_rot270,
    "transpose": _op_transpose,
    "anti_transpose": _op_anti_transpose,
    # movement
    "gravity": _op_gravity,
    "ray_fill": _op_ray_fill,
    # color
    "color_map": _op_color_map,
    # crops
    "crop_fixed": _op_crop_fixed,
    "crop_bbox_nonzero": _op_crop_bbox_nonzero,
    "crop_bbox_color": _op_crop_bbox_color,
    "crop_bbox_rarest": _op_crop_bbox_rarest,
    # tiling
    "tile_map": _op_tile_map,
    # split + combine halves
    "split_merge": _op_split_merge,
    # fill zeros from a periodic pattern
    "periodic_fill": _op_periodic_fill,
    # object-level (connected components)
    "keep_largest_component": _op_keep_largest_component,
    "crop_to_largest_component": _op_crop_to_largest_component,
    "components_serialize": _op_components_serialize,
    "components_frequency_rank": _op_components_frequency_rank,
    "seed_recolor": _op_seed_recolor,
    "crop_to_marker_adjacent": _op_crop_to_marker_adjacent,
    "shape_match_recolor": _op_shape_match_recolor,
    "block_corner_ray": _op_block_corner_ray,
    "seed_ray_fill": _op_seed_ray_fill,
    # Auto-applied by LearnerExtender for puzzle c1d99e64
    "fill_zero_row_col": _op_fill_zero_row_col,
    # Auto-applied by LearnerExtender for puzzle 50cb2852
    "inner_border_fill": _op_inner_border_fill,
    # Auto-applied by LearnerExtender for puzzle 253bf280
    "connect_markers": _op_connect_markers,
    # Auto-applied by LearnerExtender for puzzle 496994bd
    "mirror_top_blocks_to_bottom": _op_mirror_top_blocks_to_bottom,
    # Auto-applied by LearnerExtender for puzzle 54d82841
    "place_gap_markers_below": _op_place_gap_markers_below,
    # Auto-applied by LearnerExtender for puzzle 780d0b14
    "split_region_corner_colors": _op_split_region_corner_colors,
    # Auto-applied by LearnerExtender for puzzle 95990924
    "block_corner_markers": _op_block_corner_markers,
    # Auto-applied by LearnerExtender for puzzle a740d043
    "extract_color_bbox_and_fill_down": _op_extract_color_bbox_and_fill_down,
    # Auto-applied by LearnerExtender for puzzle f25ffba3
    "vertical_symmetric_tile": _op_vertical_symmetric_tile,
    # Auto-applied by LearnerExtender for puzzle ce22a75a
    "place_3x3_blocks_around_markers": _op_place_3x3_blocks_around_markers,
}


def dsl_apply(program: DslProgram,
               grid: List[List[int]]
               ) -> List[List[int]]:
    """Apply a DSL program to a grid, returning a nested-list grid.

    Ops are applied left-to-right. Raises ValueError on unknown op
    name or invalid params. Accepts and returns plain Python lists
    so callers don't need to touch numpy.
    """
    arr = np.array(grid, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"dsl_apply: expected 2D grid, got shape {arr.shape}")
    for op in program:
        name = op.get("op")
        if name not in OPS:
            raise ValueError(f"dsl_apply: unknown op {name!r}")
        arr = OPS[name](arr, op.get("params", {}))
    return arr.tolist()


    return arr.tolist()


# ---------------------------------------------------------------------------
# Training-set tester — used by the inference loop's TEST protocol so the
# LLM can run a candidate program against all training pairs mid-turn and
# see a structured pass/fail report before committing.
# ---------------------------------------------------------------------------

def run_program_on_examples(program: DslProgram,
                              train_examples: List[Dict[str, Any]],
                              *,
                              max_mismatch_cells: int = 12,
                              ) -> Dict[str, Any]:
    """Run `program` on each training input and diff against the expected output.

    Returns a dict:
      {
        "all_match": bool,
        "pair_count": int,
        "match_count": int,
        "error": Optional[str],          # set if the program is invalid
        "results": [
          {
            "index": int,
            "status": "match" | "shape_mismatch" | "cell_mismatch" | "error",
            "expected_shape": [h, w],
            "actual_shape": [h, w] | None,
            "mismatch_cells": int,
            "sample_diffs": [[y, x, expected, actual], ...],
            "error": Optional[str],
            "actual": List[List[int]] | None,
          }, ...
        ],
      }

    Exceptions raised by `dsl_apply` are caught per-pair AND at the top
    level. A top-level validation error (unknown op before any pair runs)
    is reported via the `error` field; per-pair errors are reported in
    the matching result entry.
    """
    if not isinstance(program, list):
        return {
            "all_match": False, "pair_count": 0, "match_count": 0,
            "error": f"program must be a list of ops, got {type(program).__name__}",
            "results": [],
        }

    results: List[Dict[str, Any]] = []
    match_count = 0
    for idx, ex in enumerate(train_examples):
        expected = ex.get("output")
        inp = ex.get("input")
        if expected is None or inp is None:
            results.append({
                "index": idx, "status": "error",
                "expected_shape": None, "actual_shape": None,
                "mismatch_cells": 0, "sample_diffs": [],
                "error": "missing input/output in train example",
                "actual": None,
            })
            continue

        exp_h = len(expected)
        exp_w = len(expected[0]) if exp_h else 0

        try:
            actual = dsl_apply(program, inp)
        except Exception as e:
            results.append({
                "index": idx, "status": "error",
                "expected_shape": [exp_h, exp_w], "actual_shape": None,
                "mismatch_cells": 0, "sample_diffs": [],
                "error": f"{type(e).__name__}: {e}",
                "actual": None,
            })
            continue

        act_h = len(actual)
        act_w = len(actual[0]) if act_h else 0

        if act_h != exp_h or act_w != exp_w:
            results.append({
                "index": idx, "status": "shape_mismatch",
                "expected_shape": [exp_h, exp_w],
                "actual_shape": [act_h, act_w],
                "mismatch_cells": 0, "sample_diffs": [],
                "error": None, "actual": actual,
            })
            continue

        diffs: List[List[int]] = []
        mismatch = 0
        for y in range(exp_h):
            for x in range(exp_w):
                if actual[y][x] != expected[y][x]:
                    mismatch += 1
                    if len(diffs) < max_mismatch_cells:
                        diffs.append([y, x, expected[y][x], actual[y][x]])

        if mismatch == 0:
            match_count += 1
            results.append({
                "index": idx, "status": "match",
                "expected_shape": [exp_h, exp_w],
                "actual_shape": [act_h, act_w],
                "mismatch_cells": 0, "sample_diffs": [],
                "error": None, "actual": actual,
            })
        else:
            results.append({
                "index": idx, "status": "cell_mismatch",
                "expected_shape": [exp_h, exp_w],
                "actual_shape": [act_h, act_w],
                "mismatch_cells": mismatch, "sample_diffs": diffs,
                "error": None, "actual": actual,
            })

    return {
        "all_match": match_count == len(train_examples) and len(train_examples) > 0,
        "pair_count": len(train_examples),
        "match_count": match_count,
        "error": None,
        "results": results,
    }


def format_test_report(report: Dict[str, Any],
                        *,
                        include_actual_grid: bool = True,
                        max_grid_cells: int = 120,
                        ) -> str:
    """Render a test_program report as a compact ASCII block for LLM prompts.

    Caller controls whether to echo the `actual` grid for mismatches; set
    False when the report is only being shown as an early-fail nudge.
    """
    if report.get("error"):
        return f"❌ program error: {report['error']}"

    lines: List[str] = []
    pc = report["pair_count"]
    mc = report["match_count"]
    status = "✅ all train pairs match" if report["all_match"] else (
        f"❌ {mc}/{pc} train pairs match")
    lines.append(status)

    for r in report["results"]:
        idx = r["index"]
        st = r["status"]
        if st == "match":
            lines.append(f"  pair {idx}: match")
            continue
        if st == "error":
            lines.append(f"  pair {idx}: ERROR — {r['error']}")
            continue
        if st == "shape_mismatch":
            lines.append(
                f"  pair {idx}: shape mismatch — expected "
                f"{r['expected_shape'][0]}x{r['expected_shape'][1]}, "
                f"got {r['actual_shape'][0]}x{r['actual_shape'][1]}"
            )
        else:  # cell_mismatch
            lines.append(
                f"  pair {idx}: {r['mismatch_cells']} cell(s) wrong "
                f"(shape {r['actual_shape'][0]}x{r['actual_shape'][1]})"
            )
            for y, x, exp, act in r["sample_diffs"]:
                lines.append(f"    ({y},{x}): expected {exp}, got {act}")

        if include_actual_grid and r.get("actual") is not None:
            grid = r["actual"]
            h = len(grid)
            w = len(grid[0]) if h else 0
            if h * w <= max_grid_cells:
                lines.append("    actual:")
                for row in grid:
                    lines.append("      " + "".join(str(v) for v in row))

    return "\n".join(lines)



# ---------------------------------------------------------------------------
# Token view — for stagnation detection and human-readable logging
# ---------------------------------------------------------------------------

def _op_tokens(op: DslOp) -> List[str]:
    name = op.get("op", "?")
    params = op.get("params", {}) or {}
    if name == "gravity":
        return ["gravity", str(params.get("direction", "?"))]
    if name == "ray_fill":
        tokens = ["ray_fill"]
        for d in params.get("directions", []) or []:
            tokens.append(str(d))
        stop = params.get("stop_on", "nonzero")
        tokens.append(f"stop={stop}")
        if params.get("seed_colors"):
            tokens.append("seeds=" + ",".join(
                str(int(c)) for c in params["seed_colors"]))
        if params.get("paint_color") is not None:
            tokens.append(f"paint={int(params['paint_color'])}")
        return tokens
    if name == "color_map":
        mapping = params.get("mapping", {}) or {}
        if not mapping:
            return ["color_map"]
        pairs = sorted(
            ((int(k), int(v)) for k, v in mapping.items() if int(k) != int(v)),
            key=lambda kv: kv[0],
        )
        return ["color_map"] + [f"{k}->{v}" for k, v in pairs]
    if name == "crop_fixed":
        return [
            "crop_fixed",
            f"y={params.get('y')}",
            f"x={params.get('x')}",
            f"h={params.get('h')}",
            f"w={params.get('w')}",
        ]
    if name == "crop_bbox_nonzero":
        return ["crop", "bbox", "nonzero"]
    if name == "crop_bbox_color":
        return ["crop", "bbox", "color", str(params.get("color"))]
    if name == "crop_bbox_rarest":
        return ["crop", "bbox", "rarest"]
    if name == "tile_map":
        fh = params.get("fh")
        fw = params.get("fw")
        rules = params.get("rules", {}) or {}
        tokens = ["tile_map", f"fh={fh}", f"fw={fw}"]
        for v in sorted(rules.keys()):
            rt = rules[v][0] if rules[v] else "?"
            tokens.append(f"{v}:{rt}")
        return tokens
    if name == "split_merge":
        return [
            "split_merge",
            f"axis={params.get('axis')}",
            f"op={params.get('operator')}",
            f"color={params.get('output_color')}",
        ]
    if name == "periodic_fill":
        return [
            "periodic_fill",
            f"ph={params.get('period_h')}",
            f"pw={params.get('period_w')}",
        ]
    if name in ("keep_largest_component", "crop_to_largest_component"):
        return [
            name,
            f"conn={params.get('connectivity', 4)}",
            f"which={params.get('which', 'largest')}",
        ]
    if name == "components_serialize":
        return [
            name,
            f"axis={params.get('axis', 'x')}",
            f"conn={params.get('connectivity', 4)}",
        ]
    if name == "seed_recolor":
        return [
            name,
            f"conn={params.get('connectivity', 4)}",
        ]
    if name == "seed_ray_fill":
        rays = params.get("rays") or []
        ray_tok = ",".join(f"{r[0]},{r[1]}" for r in rays)
        return [
            name,
            f"rays=[{ray_tok}]",
            f"seeds={params.get('seeds', 'all_nonzero')}",
            f"stop={params.get('stop_at', 'boundary')}",
        ]
    if name == "components_frequency_rank":
        return [
            name,
            f"orient={params.get('orientation', 'col')}",
            f"conn={params.get('connectivity', 4)}",
        ]
    if name == "crop_to_marker_adjacent":
        return [
            name,
            f"marker={params.get('marker_color')}",
            f"conn={params.get('connectivity', 4)}",
        ]
    if name == "shape_match_recolor":
        return [
            name,
            f"conn={params.get('connectivity', 4)}",
        ]
    if name == "block_corner_ray":
        emissions = params.get("emissions") or {}
        tokens = [
            name,
            f"block={params.get('block_h', 2)}x{params.get('block_w', 2)}",
        ]
        for color in sorted(emissions):
            corner, dy, dx = emissions[color]
            tokens.append(f"{color}:{corner}({dy:+},{dx:+})")
        return tokens
    # geometric ops are self-describing
    return [name]


def program_tokens(program: DslProgram) -> List[str]:
    """Flat string view of a program for the stagnation detector."""
    out: List[str] = []
    for op in program:
        out.extend(_op_tokens(op))
    return out


def program_rule_text(program: DslProgram) -> str:
    """Human-readable one-line description of a program."""
    parts: List[str] = []
    for op in program:
        name = op.get("op", "?")
        params = op.get("params", {}) or {}
        if name == "gravity":
            parts.append(f"gravity pulls non-zero cells {params.get('direction')}")
        elif name == "ray_fill":
            dirs = ", ".join(params.get("directions", []) or []) or "?"
            stop = params.get("stop_on", "nonzero")
            seeds = params.get("seed_colors")
            seed_desc = (
                f"color{{{','.join(str(c) for c in seeds)}}}"
                if seeds else "every non-zero cell")
            stop_desc = ("until hitting a non-zero cell" if stop == "nonzero"
                          else "all the way to the grid edge")
            parts.append(
                f"ray-fill: {seed_desc} projects its color along "
                f"[{dirs}] {stop_desc}")
        elif name == "color_map":
            mapping = params.get("mapping", {}) or {}
            changes = ",".join(
                f"{k}→{v}" for k, v in sorted(mapping.items()) if k != v)
            parts.append(f"per-cell color remap ({changes})")
        elif name == "crop_fixed":
            parts.append(
                f"crop at fixed offset (y={params.get('y')}, "
                f"x={params.get('x')}, h={params.get('h')}, "
                f"w={params.get('w')})")
        elif name == "crop_bbox_nonzero":
            parts.append("crop to bounding box of non-zero cells")
        elif name == "crop_bbox_color":
            parts.append(
                f"crop to bounding box of color {params.get('color')}")
        elif name == "crop_bbox_rarest":
            parts.append(
                "crop to bounding box of the rarest non-zero color")
        elif name == "tile_map":
            parts.append(
                f"tile by ({params.get('fh')},{params.get('fw')}) with "
                f"per-value training-derived mapping")
        elif name == "split_merge":
            axis_name = {"h": "horizontally", "v": "vertically"}.get(
                params.get("axis"), params.get("axis"))
            parts.append(
                f"split {axis_name} and combine halves via "
                f"{params.get('operator')}, "
                f"recolor to {params.get('output_color')}")
        elif name == "periodic_fill":
            parts.append(
                f"fill zeros from periodic pattern "
                f"({params.get('period_h')}x{params.get('period_w')})")
        elif name == "keep_largest_component":
            w = params.get("which", "largest")
            parts.append(
                f"keep only the {w} connected non-zero component")
        elif name == "crop_to_largest_component":
            w = params.get("which", "largest")
            parts.append(
                f"crop to the bounding box of the {w} "
                "connected component")
        elif name == "components_serialize":
            axis = params.get("axis", "x")
            parts.append(
                f"collapse a {('horizontal' if axis == 'x' else 'vertical')} "
                f"line of components into a 1D vector of their colors")
        elif name == "seed_recolor":
            parts.append(
                "recolor each multi-cell component to the color of the "
                "singleton 'seed' cell whose column (or row) falls "
                "inside its bounding box")
        elif name == "components_frequency_rank":
            orient = params.get("orientation", "col")
            parts.append(
                f"emit non-background colors as a {orient}-vector, "
                "ordered by component count descending")
        elif name == "crop_to_marker_adjacent":
            parts.append(
                f"crop to the bounding box of the component sitting "
                f"next to a marker cell of color "
                f"{params.get('marker_color')}")
        elif name == "shape_match_recolor":
            parts.append(
                "recolor each background-color component whose shape "
                "matches a template component (of another color) to "
                "that template's color")
        elif name == "block_corner_ray":
            emissions = params.get("emissions") or {}
            bh = params.get("block_h", 2)
            bw = params.get("block_w", 2)
            legend = ", ".join(
                f"{c}:{e[0]}→({e[1]:+},{e[2]:+})"
                for c, e in sorted(emissions.items()))
            parts.append(
                f"each {bh}×{bw} solid-color block emits a diagonal ray "
                f"to the edge ({legend})")
        elif name == "flip_h":
            parts.append("flip horizontally (left-right mirror)")
        elif name == "flip_v":
            parts.append("flip vertically (up-down mirror)")
        elif name == "rot90":
            parts.append("rotate 90 degrees counter-clockwise")
        elif name == "rot180":
            parts.append("rotate 180 degrees")
        elif name == "rot270":
            parts.append("rotate 270 degrees counter-clockwise (90 cw)")
        elif name == "transpose":
            parts.append("transpose (reflect across main diagonal)")
        elif name == "anti_transpose":
            parts.append(
                "anti-transpose (reflect across anti-diagonal)")
        else:
            parts.append(name)
    return " then ".join(parts) if parts else "(empty program)"
