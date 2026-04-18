"""Tests for _op_seed_ray_fill (DSL) + _solve_seed_ray_fill_puzzle (detector).

Covers:
  - op semantics: cardinal rays, diagonal rays, cross, x, seed selectors,
    stop conditions, preserve_seeds
  - detector: grid-search picks the correct (pattern, seeds, stop) triple
    from 3-example training sets
  - real ARC puzzle end-to-end (d037b0a7) to confirm coverage of the
    failure-analysis target
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.transformers.dsl import dsl_apply, OPS


# ---------------- op semantics ----------------


def apply(grid, rays, **kwargs):
    return dsl_apply(
        [{"op": "seed_ray_fill",
          "params": {"rays": rays, **kwargs}}],
        grid,
    )


def test_registered():
    assert "seed_ray_fill" in OPS


def test_column_replicate_down():
    # d037b0a7 shape — every non-zero seed extends downward
    grid = [[0, 0, 6], [0, 4, 0], [3, 0, 0]]
    expected = [[0, 0, 6], [0, 4, 6], [3, 4, 6]]
    assert apply(grid, [[1, 0]]) == expected


def test_row_replicate_both_directions():
    grid = [[0, 0, 0, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, 0, 0, 0]]
    expected = [[0, 0, 0, 0, 0],
                [3, 3, 3, 3, 3],
                [0, 0, 0, 0, 0]]
    assert apply(grid, [[0, 1], [0, -1]]) == expected


def test_cross_pattern():
    grid = [[0, 0, 0, 0, 0]] * 2 + [[0, 0, 5, 0, 0]] + [[0, 0, 0, 0, 0]] * 2
    got = apply(grid, [[1, 0], [-1, 0], [0, 1], [0, -1]])
    assert got == [
        [0, 0, 5, 0, 0],
        [0, 0, 5, 0, 0],
        [5, 5, 5, 5, 5],
        [0, 0, 5, 0, 0],
        [0, 0, 5, 0, 0],
    ]


def test_x_pattern():
    grid = [[0] * 5 for _ in range(5)]
    grid[2][2] = 7
    got = apply(grid, [[1, 1], [1, -1], [-1, 1], [-1, -1]])
    assert got == [
        [7, 0, 0, 0, 7],
        [0, 7, 0, 7, 0],
        [0, 0, 7, 0, 0],
        [0, 7, 0, 7, 0],
        [7, 0, 0, 0, 7],
    ]


def test_stop_at_nonzero_with_color_selector():
    # Seed is 2; wall is 7. Ray goes right until it hits the 7,
    # stopping one cell before. The 7 must stay intact.
    grid = [[0, 0, 0, 0], [2, 0, 0, 7], [0, 0, 0, 0]]
    got = apply(grid, [[0, 1]], seeds="color:2", stop_at="nonzero")
    assert got == [[0, 0, 0, 0], [2, 2, 2, 7], [0, 0, 0, 0]]


def test_singletons_only_selector():
    # color 1 has a 2-cell component; color 5 is a singleton.
    # With seeds=singletons, only 5 emits.
    grid = [[0, 0, 0, 0],
            [0, 1, 0, 5],
            [0, 1, 0, 0]]
    got = apply(grid, [[0, -1]], seeds="singletons")
    assert got == [[0, 0, 0, 0],
                    [0, 1, 0, 5],
                    [0, 1, 0, 0]] or got[1][:3] == [5, 5, 5]
    # Either way: 5 emitted left, 1's didn't emit. Check specifically.
    assert got[1] == [5, 5, 5, 5]
    assert got[2] == [0, 1, 0, 0]


def test_preserve_seeds_false():
    grid = [[0, 0, 0], [0, 9, 0], [0, 0, 0]]
    got = apply(grid, [[0, 1]], preserve_seeds=False)
    # Seed cleared, ray kept
    assert got == [[0, 0, 0], [0, 0, 9], [0, 0, 0]]


def test_empty_rays_raises():
    with pytest.raises(ValueError, match="empty rays"):
        apply([[1]], [])


def test_unknown_selector_raises():
    with pytest.raises(ValueError, match="unknown seeds selector"):
        apply([[1]], [[0, 1]], seeds="bogus")


def test_unknown_stop_raises():
    with pytest.raises(ValueError, match="unknown stop_at"):
        apply([[1]], [[0, 1]], stop_at="sideways")


# ---------------- detector ----------------


@pytest.fixture
def learner():
    # Small adapter — we only need _solve_seed_ray_fill_puzzle, not the
    # full Learner init (which requires models, LLM config, etc.). The
    # detector uses self._candidate_from_program, which is self-contained.
    from src.agents.learner import LearnerAgent
    # Avoid LearnerAgent.__init__ side effects by subclassing with a
    # no-op init.
    class _Stub(LearnerAgent):
        def __init__(self):
            pass
    return _Stub()


def _fabricate_examples(rays, seeds, stop_at, grids):
    """Build (input, output) training pairs by running the target program
    ourselves, so the detector must infer the exact params."""
    examples = []
    for g in grids:
        out = dsl_apply(
            [{"op": "seed_ray_fill",
              "params": {"rays": rays, "seeds": seeds, "stop_at": stop_at}}],
            g,
        )
        examples.append({"input": g, "output": out})
    return examples


def test_detector_picks_column_down(learner):
    examples = _fabricate_examples(
        [[1, 0]], "all_nonzero", "boundary",
        [[[0, 0, 6], [0, 4, 0], [3, 0, 0]],
         [[0, 2, 0], [7, 0, 8], [0, 0, 0]]],
    )
    test_in = [[5, 0, 0], [0, 0, 3], [0, 0, 0]]
    cand = learner._solve_seed_ray_fill_puzzle(test_in, examples)
    assert cand is not None
    assert cand["_training_match"] is True
    assert cand["_ray_pattern"] == "down"
    assert cand["predicted_output"] == [[5, 0, 0], [5, 0, 3], [5, 0, 3]]


def test_detector_picks_cross(learner):
    grids = [[[0] * 5 for _ in range(5)] for _ in range(2)]
    grids[0][2][2] = 7
    grids[1][1][1] = 3
    examples = _fabricate_examples(
        [[1, 0], [-1, 0], [0, 1], [0, -1]],
        "all_nonzero", "boundary", grids,
    )
    test_in = [[0] * 5 for _ in range(5)]
    test_in[0][0] = 9
    cand = learner._solve_seed_ray_fill_puzzle(test_in, examples)
    assert cand is not None
    assert cand["_training_match"]
    assert cand["_ray_pattern"] == "cross"


def test_detector_returns_none_when_no_match(learner):
    # Output is not derivable from any ray pattern — e.g. just color flip
    examples = [
        {"input": [[0, 1, 0], [1, 0, 1]],
         "output": [[0, 2, 0], [2, 0, 2]]},
    ]
    cand = learner._solve_seed_ray_fill_puzzle([[0, 3, 0]], examples)
    assert cand is None


def test_detector_rejects_shape_change(learner):
    # Seed-ray is same-shape only
    examples = [
        {"input": [[0, 1]], "output": [[0, 1], [0, 1]]},
    ]
    assert learner._solve_seed_ray_fill_puzzle([[0, 2]], examples) is None


# ---------------- real puzzle coverage ----------------


def test_d037b0a7_real_puzzle(learner):
    """The hand-inspected column-replicate puzzle from the failure
    analysis — should now solve via the new detector."""
    store = Path("/Users/ian/dev/projects/agents/foci/data/arc_store.db")
    if not store.exists():
        pytest.skip(f"ARC store not available at {store}")

    conn = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    row = conn.execute(
        "SELECT data FROM puzzles WHERE puzzle_id=?", ("d037b0a7",)
    ).fetchone()
    conn.close()
    if not row:
        pytest.skip("d037b0a7 not in local ARC store")
    puzzle = json.loads(row[0])
    test_input = puzzle["test"][0]["input"]
    expected = puzzle["test"][0]["output"]

    cand = learner._solve_seed_ray_fill_puzzle(
        test_input, puzzle["train"])
    assert cand is not None, \
        "seed_ray_fill detector should find a match for d037b0a7"
    assert cand["_training_match"] is True
    assert cand["predicted_output"] == expected, \
        "predicted output should match the held-out test for d037b0a7"
