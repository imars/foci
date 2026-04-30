# tests/test_arc_cli.py
"""Argparse-level tests for tools/arc/arc.py.

These don't run real solves — they exercise the parser to confirm:

1. After PR #421 (LearnerAgent split), arc.py imports cleanly. Before this
   PR, the four `from src.agents.learner import LearnerAgent` calls inside
   command handlers would AttributeError on access of solve_arc_iterative /
   solve_arc_batch / TRANSFORMER_TIERS.
2. The new --extend-on-failure flag is wired on solve-iter, solve-iter-batch,
   and solve-iter-remote and defaults to False.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _load_arc_module():
    """Load tools/arc/arc.py as a module so we can call build_parser()."""
    path = PROJECT_ROOT / "tools" / "arc" / "arc.py"
    spec = importlib.util.spec_from_file_location("arc_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def parser():
    return _load_arc_module().build_parser()


# ---------------------------------------------------------------------------
# Post-#421 smoke: arc.py module imports without exploding on stale
# LearnerAgent references.
# ---------------------------------------------------------------------------

class TestModuleImports:
    def test_arc_module_imports(self):
        # Import is the test. Before the rename, accessing
        # LearnerAgent.TRANSFORMER_TIERS / .DEFAULT_TIER inside cmd_tiers
        # didn't fire on import (lazy), but cmd_tiers / cmd_solve_iter
        # / cmd_solve_iter_batch / cmd_solve_iter_remote / cmd_bootstrap_symbolic
        # all called LearnerAgent.* which no longer exists. We can't run
        # those handlers without a real LLM, but we CAN verify the
        # imports resolve cleanly when the handlers are invoked.
        mod = _load_arc_module()
        # Spot-check the handlers exist and are callable refs
        for name in ("cmd_tiers", "cmd_solve_iter", "cmd_solve_iter_batch",
                     "cmd_solve_iter_remote", "cmd_bootstrap_symbolic"):
            assert callable(getattr(mod, name)), (
                f"{name} missing or not callable")


# ---------------------------------------------------------------------------
# --extend-on-failure flag: parsed, default False, exposed on the right
# subcommands.
# ---------------------------------------------------------------------------

class TestExtendOnFailureFlag:
    def test_solve_iter_default_false(self, parser):
        ns = parser.parse_args(["solve-iter", "abcd1234"])
        assert ns.extend_on_failure is False

    def test_solve_iter_flag_sets_true(self, parser):
        ns = parser.parse_args(
            ["solve-iter", "abcd1234", "--extend-on-failure"])
        assert ns.extend_on_failure is True

    def test_solve_iter_batch_default_false(self, parser):
        ns = parser.parse_args(["solve-iter-batch"])
        assert ns.extend_on_failure is False

    def test_solve_iter_batch_flag_sets_true(self, parser):
        ns = parser.parse_args(
            ["solve-iter-batch", "--extend-on-failure"])
        assert ns.extend_on_failure is True

    def test_solve_iter_remote_flag_sets_true(self, parser):
        ns = parser.parse_args([
            "solve-iter-remote",
            "--puzzle-list", "/tmp/pids.txt",
            "--llm-provider", "anthropic",
            "--llm-model", "claude-opus-4-7",
            "--extend-on-failure",
        ])
        assert ns.extend_on_failure is True


# ---------------------------------------------------------------------------
# Post-#421 method-residency invariant: ARC-specific class methods/attributes
# live on ARCLearner, not LearnerAgent. arc.py used to access them via
# LearnerAgent.* (broken since #421); a regression here would silently
# re-break the CLI.
# ---------------------------------------------------------------------------

class TestARCLearnerResidency:
    def test_arc_methods_on_arclearner_not_base(self):
        from src.agents.learner import LearnerAgent
        from src.agents.arc_learner import ARCLearner

        # Sentinel set: these are the exact attrs arc.py reaches for via
        # ARCLearner.<name>. If any moves back to LearnerAgent (or
        # disappears from ARCLearner), the CLI silently breaks.
        for name in (
                "TRANSFORMER_TIERS", "DEFAULT_TIER",
                "_candidate_from_program",
                "_solve_geometric_puzzle", "_solve_color_map_puzzle",
                "_solve_crop_puzzle", "_solve_gravity_puzzle",
                "_solve_marker_crop_puzzle", "_solve_split_merge_puzzle",
                "_solve_periodic_fill_puzzle", "_solve_object_level_puzzle",
                "_solve_tiling_puzzle",
                "solve_arc", "solve_arc_iterative", "solve_arc_batch",
        ):
            assert hasattr(ARCLearner, name), (
                f"ARCLearner missing required attr {name!r} — arc.py "
                f"reaches for it as ARCLearner.{name}")
            # Also assert it's NOT on the base, so we catch the case where
            # somebody promotes it back up but leaves arc.py unchanged.
            assert not hasattr(LearnerAgent, name), (
                f"LearnerAgent unexpectedly carries {name!r} — if this "
                f"became a base capability, arc.py should be reviewed for "
                f"the right call site.")
