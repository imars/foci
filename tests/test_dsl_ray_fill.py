"""Tests for the ray_fill DSL primitive.

ray_fill projects each seed cell's color along specified directions
until it hits a barrier. See src/transformers/dsl.py::_op_ray_fill.
"""
import pytest

from src.transformers.dsl import (
    dsl_apply, program_rule_text, program_tokens,
    run_program_on_examples,
)


def _rf(**params):
    return [{"op": "ray_fill", "params": params}]


# ── basic directional coverage ────────────────────────────────────


def test_ray_fill_right_stops_at_nonzero():
    grid = [[1, 0, 0, 0, 0],
            [0, 2, 0, 0, 3]]
    out = dsl_apply(_rf(directions=["right"]), grid)
    assert out == [
        [1, 1, 1, 1, 1],
        [0, 2, 2, 2, 3],  # 2 extends to just before 3
    ]


def test_ray_fill_down_stops_at_nonzero():
    grid = [[2, 0],
            [0, 3],
            [0, 0],
            [0, 0]]
    out = dsl_apply(_rf(directions=["down"]), grid)
    assert out == [
        [2, 0],
        [2, 3],
        [2, 3],
        [2, 3],
    ]


def test_ray_fill_left_up_combined():
    grid = [[0, 0, 3],
            [0, 0, 0],
            [0, 0, 0]]
    out = dsl_apply(_rf(directions=["left", "down"]), grid)
    assert out == [
        [3, 3, 3],
        [0, 0, 3],
        [0, 0, 3],
    ]


def test_ray_fill_diagonals():
    grid = [[0, 0, 0],
            [0, 5, 0],
            [0, 0, 0]]
    out = dsl_apply(
        _rf(directions=["up_left", "up_right", "down_left", "down_right"]),
        grid)
    assert out == [
        [5, 0, 5],
        [0, 5, 0],
        [5, 0, 5],
    ]


# ── barrier behavior ──────────────────────────────────────────────


def test_ray_fill_stop_on_nonzero_never_overwrites_seeds():
    """Seed at (0,0) can't overwrite the seed at (0,2) — even if their
    directions cross."""
    grid = [[1, 0, 2]]
    out = dsl_apply(_rf(directions=["right"]), grid)
    assert out == [[1, 1, 2]]  # 1 stops before 2


def test_ray_fill_stop_on_boundary_overwrites():
    grid = [[1, 0, 0, 2]]
    out = dsl_apply(_rf(directions=["right"], stop_on="boundary",
                         seed_colors=[1]), grid)
    # seed=1 goes all the way; 2 is NOT a seed so doesn't emit
    assert out == [[1, 1, 1, 1]]


def test_ray_fill_max_steps_caps_run():
    grid = [[1, 0, 0, 0, 0]]
    out = dsl_apply(_rf(directions=["right"], max_steps=2), grid)
    assert out == [[1, 1, 1, 0, 0]]


# ── seed + paint customization ────────────────────────────────────


def test_ray_fill_seed_colors_filter():
    """Only color 1 emits; color 2 is inert but blocks."""
    grid = [[1, 0, 2, 0, 0]]
    out = dsl_apply(_rf(directions=["right"], seed_colors=[1]), grid)
    assert out == [[1, 1, 2, 0, 0]]


def test_ray_fill_paint_color_override():
    grid = [[1, 0, 0, 0]]
    out = dsl_apply(_rf(directions=["right"], paint_color=7), grid)
    # seed keeps its color, painted cells take paint_color
    assert out == [[1, 7, 7, 7]]


# ── barrier semantics + overlap behavior ─────────────────────────


def test_ray_fill_barriers_from_original_grid():
    """Under stop_on=nonzero, each ray's barrier is read from the
    ORIGINAL grid, so both seeds reach their full range — the overlap
    zone is resolved by iteration order (row-major, so later seeds win
    on contested cells)."""
    # Seed 1 at (0,0) paints right, barrier at (0,3). Seed 2 at (0,3)
    # paints left, barrier at (0,0). They overlap on (0,1) and (0,2).
    out = dsl_apply(_rf(directions=["right", "left"]), [[1, 0, 0, 2]])
    assert out == [[1, 2, 2, 2]]  # seed 2 is processed later, wins


def test_ray_fill_non_overlapping_seeds_are_order_independent():
    """When seeds don't contest the same cells, result is independent
    of their order in the grid."""
    g1 = [[1, 0, 0, 0, 0, 2]]  # both paint into separate halves
    out = dsl_apply(_rf(directions=["right"]), g1)
    # 1 paints (0,1..4); 2 hits boundary from right but doesn't paint
    # (it has no empty cells to its right with stop_on=nonzero).
    assert out == [[1, 1, 1, 1, 1, 2]]


# ── validation errors ─────────────────────────────────────────────


def test_ray_fill_missing_directions_raises():
    with pytest.raises(ValueError, match="directions"):
        dsl_apply([{"op": "ray_fill", "params": {}}], [[0]])


def test_ray_fill_unknown_direction_raises():
    with pytest.raises(ValueError, match="unknown direction"):
        dsl_apply(_rf(directions=["sideways"]), [[0]])


def test_ray_fill_bad_stop_on_raises():
    with pytest.raises(ValueError, match="stop_on"):
        dsl_apply(_rf(directions=["up"], stop_on="forever"), [[1]])


# ── serialization ─────────────────────────────────────────────────


def test_ray_fill_tokens_capture_params():
    toks = program_tokens(_rf(directions=["down", "right"],
                               stop_on="boundary",
                               seed_colors=[1, 2],
                               paint_color=7))
    assert "ray_fill" in toks
    assert "down" in toks and "right" in toks
    assert "stop=boundary" in toks
    assert any("seeds=" in t for t in toks)
    assert "paint=7" in toks


def test_ray_fill_rule_text_human_readable():
    text = program_rule_text(_rf(directions=["down"]))
    assert "ray-fill" in text
    assert "down" in text
    assert "non-zero" in text


# ── integration with run_program_on_examples (the test-tool path) ─


def test_ray_fill_via_test_tool_reports_match():
    # Canonical "stripes extend right" puzzle.
    examples = [
        {"input":  [[1, 0, 0], [0, 2, 0]],
         "output": [[1, 1, 1], [0, 2, 2]]},
        {"input":  [[3, 0], [0, 4]],
         "output": [[3, 3], [0, 4]]},
    ]
    report = run_program_on_examples(_rf(directions=["right"]), examples)
    assert report["all_match"] is True
    assert report["match_count"] == 2
