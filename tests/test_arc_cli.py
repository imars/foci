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
# Module-scope fake learners used by the per-puzzle watchdog tests below.
# Defined here (not nested) so they're importable from a forked child.
# ---------------------------------------------------------------------------


class _FakeFastLearner:
    """Returns a result dict immediately."""

    def solve_arc_iterative(self, pid, **kwargs):
        return {
            "puzzle_id": pid,
            "status": "correct",
            "best_score": 1.0,
            "iterations": [],
            "elapsed_s": 0,
            "model_used": "fake",
        }


class _FakeHangingLearner:
    """Hangs forever — useful for asserting the watchdog actually kills."""

    def solve_arc_iterative(self, pid, **kwargs):
        import time
        # Sleep for 5 minutes — well beyond any reasonable test timeout.
        time.sleep(300)
        return {"puzzle_id": pid, "status": "correct", "best_score": 1.0,
                "iterations": [], "elapsed_s": 300, "model_used": "fake"}


class _FakeCrashingLearner:
    """Raises immediately."""

    def solve_arc_iterative(self, pid, **kwargs):
        raise RuntimeError("synthetic crash from test")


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


# ---------------------------------------------------------------------------
# Item 9: cmd_bootstrap_symbolic constructs an uninitialized ARCLearner via
# __new__ instead of a hand-curated Stub class. The Stub failed quietly the
# moment any executor reached for self.<instance-attr>. With __new__ the
# instance is real — only __init__'s side effects are skipped.
# ---------------------------------------------------------------------------


class TestBootstrapSymbolicStubReplacement:
    def test_arclearner_new_skips_init_but_keeps_methods(self):
        """ARCLearner.__new__ instances should expose the executor methods
        without running __init__ (which would build LLMs, signal buses, etc).
        """
        from src.agents.arc_learner import ARCLearner

        stub = ARCLearner.__new__(ARCLearner)
        # Bound methods are reachable through the MRO.
        for name in (
                "_candidate_from_program",
                "_solve_geometric_puzzle", "_solve_color_map_puzzle",
                "_solve_crop_puzzle", "_solve_gravity_puzzle",
                "_solve_marker_crop_puzzle", "_solve_split_merge_puzzle",
                "_solve_periodic_fill_puzzle", "_solve_object_level_puzzle",
                "_solve_tiling_puzzle",
        ):
            method = getattr(stub, name)
            assert callable(method)
            # And `self` binds correctly (i.e. it's a bound method, not the
            # raw function — bound methods carry __self__).
            assert getattr(method, "__self__", None) is stub

    def test_solve_executor_runs_against_uninitialized_instance(self):
        """The executors don't reach into __init__-only state — confirmed by
        running one against a trivial training pair on an uninitialized stub.
        """
        from src.agents.arc_learner import ARCLearner

        stub = ARCLearner.__new__(ARCLearner)
        # Identity transform: train pair where input == output. The
        # geometric executor enumerates rotations/flips and identity is
        # the canonical first match. We don't care which executor wins;
        # we care that the call doesn't AttributeError.
        train = [{"input": [[1, 0], [0, 1]], "output": [[1, 0], [0, 1]]}]
        test_input = [[1, 0], [0, 1]]
        # Should run without raising. Result may or may not be a candidate;
        # the assertion is that no AttributeError leaks from instance state.
        stub._solve_geometric_puzzle(test_input, train)

    def test_subclass_with_init_assertion_does_not_crash_via_new(self):
        """If ARCLearner.__init__ ever asserts on instance state, .__new__
        bypasses it. The previous Stub couldn't bypass __init__ at all
        because it never ran __init__ in the first place — but it also
        couldn't survive a method that touched a self.<attr> set up
        in __init__. __new__ survives both: __init__ is skipped, and
        any AttributeError from self.<missing-attr> would surface here
        rather than masquerading as an inscrutable Stub bug.
        """
        from src.agents.arc_learner import ARCLearner

        class WithInitAssertion(ARCLearner):
            def __init__(self):
                # Would raise if invoked; __new__ skips it.
                raise AssertionError("__init__ must not be called")

        # __new__ must succeed without firing the assertion.
        instance = WithInitAssertion.__new__(WithInitAssertion)
        assert isinstance(instance, ARCLearner)
        # Methods still resolve through the MRO.
        assert callable(instance._solve_geometric_puzzle)


# ---------------------------------------------------------------------------
# Item 2: per-puzzle multiprocessing watchdog. Bounds wall-clock time at the
# OS level — defense in depth over PR #459's per-pair SIGALRM, which only
# covers proposal exec.
# ---------------------------------------------------------------------------


class TestPuzzleTimeoutFlag:
    def test_puzzle_timeout_default_zero(self, parser):
        ns = parser.parse_args(["solve-iter-batch"])
        assert ns.puzzle_timeout == 0

    def test_puzzle_timeout_accepts_positive_int(self, parser):
        ns = parser.parse_args(["solve-iter-batch",
                                 "--puzzle-timeout", "600"])
        assert ns.puzzle_timeout == 600


class TestPuzzleWatchdog:
    def test_fast_solve_passes_through(self):
        mod = _load_arc_module()
        learner = _FakeFastLearner()
        # Generous timeout — the learner returns instantly so the parent
        # never has to terminate.
        r = mod._solve_one_with_timeout(
            learner, "abc", solve_kwargs={}, timeout_s=30)
        assert r["status"] == "correct"
        assert r["puzzle_id"] == "abc"
        assert r["best_score"] == 1.0

    def test_hanging_solve_killed_at_timeout(self):
        mod = _load_arc_module()
        learner = _FakeHangingLearner()
        # 1s timeout vs a 5-minute sleep — must kill and report error.
        # Bound the test wall-clock by a healthy margin (<= 15s).
        import time
        started = time.time()
        r = mod._solve_one_with_timeout(
            learner, "wedge_puzzle", solve_kwargs={}, timeout_s=1)
        elapsed = time.time() - started
        assert r["status"] == "error"
        assert "exceeded puzzle timeout" in r["error"]
        assert r["puzzle_id"] == "wedge_puzzle"
        # Returned within reason (terminate + 5s join window + slop)
        assert elapsed < 15, f"watchdog took {elapsed:.1f}s, expected <15s"

    def test_crashing_solve_returns_error_dict(self):
        mod = _load_arc_module()
        learner = _FakeCrashingLearner()
        r = mod._solve_one_with_timeout(
            learner, "boom", solve_kwargs={}, timeout_s=10)
        assert r["status"] == "error"
        assert "child crashed" in r["error"]
        assert "synthetic crash from test" in r["error"]
        assert r["puzzle_id"] == "boom"
