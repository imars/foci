# tests/test_arc_extender_hook.py
"""Tests for the LearnerExtender failure-path hook in solve_arc_iterative.

The hook is exercised at two seams:

1. _mechanical_features (module-level helper) — pure function, must produce
   the same shape that scripts/mine_gaps.py used to build by hand.
2. ARCLearner._run_extender_hook — builds a puzzle_entry from the iterative
   solver's local state and delegates to LearnerExtender.propose_primitive.
   Verified with a stubbed extender so we don't make real LLM calls.

The dispatch from solve_arc_iterative itself is one `if` over status; tested
indirectly here by calling _run_extender_hook with each relevant status.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.agents.arc_learner import ARCLearner, _mechanical_features


# ---------------------------------------------------------------------------
# _mechanical_features
# ---------------------------------------------------------------------------

class TestMechanicalFeatures:
    def test_no_shape_change_no_new_colors(self):
        pairs = [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}]
        feats = _mechanical_features(pairs)
        assert feats["any_shape_change"] is False
        assert feats["avg_size_ratio"] == 1.0
        assert feats["max_new_colors"] == 0

    def test_shape_change_detected(self):
        pairs = [{"input": [[1, 2]], "output": [[1, 2], [1, 2]]}]
        feats = _mechanical_features(pairs)
        assert feats["any_shape_change"] is True
        assert feats["avg_size_ratio"] == 2.0

    def test_new_colors_in_output(self):
        pairs = [{"input": [[1, 1]], "output": [[7, 7]]}]
        feats = _mechanical_features(pairs)
        # 7 is new (not in input)
        assert feats["max_new_colors"] == 1

    def test_takes_max_new_colors_across_pairs(self):
        pairs = [
            {"input": [[1, 1]], "output": [[1, 1]]},          # 0 new
            {"input": [[1, 1]], "output": [[2, 3]]},          # 2 new
            {"input": [[1, 1]], "output": [[1, 4]]},          # 1 new
        ]
        feats = _mechanical_features(pairs)
        assert feats["max_new_colors"] == 2

    def test_keys_match_extender_prompt_template(self):
        # _PROMPT_TEMPLATE in learner_extender.py reads exactly these keys
        # from the entry's "mechanical" sub-dict. If they drift, the prompt
        # template's .format() will KeyError at runtime.
        feats = _mechanical_features([{"input": [[0]], "output": [[0]]}])
        assert set(feats.keys()) == {
            "any_shape_change", "avg_size_ratio", "max_new_colors",
        }


# ---------------------------------------------------------------------------
# ARCLearner._run_extender_hook
# ---------------------------------------------------------------------------

@pytest.fixture
def stub_learner():
    """ARCLearner with a no-op LLM and no signal bus."""
    llm = MagicMock()
    learner = ARCLearner(llm=llm, signal_bus=None)
    return learner


@pytest.fixture
def fake_train_examples():
    return [
        {"input": [[1, 0], [0, 1]], "output": [[0, 1], [1, 0]]},
        {"input": [[1, 1], [0, 0]], "output": [[1, 1], [0, 0]]},
    ]


@pytest.fixture
def fake_test_cases():
    return [{"input": [[1, 0]], "output": [[0, 1]]}]


def _mk_proposal(*, status="evaluated", matches=2, total=2,
                 name="my_op", attempts=1, elapsed=0.5):
    """Build a stand-in PrimitiveProposal whose to_dict / .name / .status etc.
    look like the real one's interface that _run_extender_hook reads."""
    p = MagicMock()
    p.status = status
    p.train_matches = matches
    p.train_total = total
    p.solves_training = (status == "evaluated" and matches == total)
    p.name = name
    p.n_attempts = attempts
    p.elapsed_s = elapsed
    # Fields the persistence layer reads — must be JSON-serializable so
    # record_proposal_outcome doesn't choke on raw MagicMocks.
    p.puzzle_id = ""
    p.code = "def _op_fake(g, p): return g"
    p.params_for_puzzle = {}
    p.search_space = []
    p.rationale = ""
    p.error = ""
    p.to_dict.return_value = {
        "status": status, "train_matches": matches,
        "train_total": total, "name": name,
        "n_attempts": attempts, "elapsed_s": elapsed,
    }
    return p


class TestRunExtenderHook:
    def test_happy_path_writes_proposal_dict(
            self, stub_learner, fake_train_examples, fake_test_cases):
        result = {"status": "wrong", "rule_description": "tile then flip"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        assert result["extender"] == proposal.to_dict.return_value
        Extender.return_value.propose_primitive.assert_called_once()

    def test_passes_puzzle_entry_with_required_keys(
            self, stub_learner, fake_train_examples, fake_test_cases):
        result = {"status": "wrong", "rule_description": "rotate 90"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="puz42",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        call = Extender.return_value.propose_primitive.call_args
        entry = call.args[0] if call.args else call.kwargs["puzzle_entry"]
        # Shape required by LearnerExtender._build_prompt + propose_primitive.
        assert entry["puzzle_id"] == "puz42"
        assert entry["train_pairs"] == fake_train_examples
        assert entry["test_pair"] == fake_test_cases[0]
        assert entry["rule_description"] == "rotate 90"
        assert set(entry["mechanical"].keys()) == {
            "any_shape_change", "avg_size_ratio", "max_new_colors",
        }

    def test_extender_exception_does_not_raise(
            self, stub_learner, fake_train_examples, fake_test_cases):
        result = {"status": "wrong", "rule_description": ""}

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.side_effect = (
                RuntimeError("upstream LLM 500"))
            # Must NOT raise — solver's verdict must survive a broken extender.
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="puz42",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        assert result["extender"]["status"] == "hook_error"
        assert "upstream LLM 500" in result["extender"]["error"]
        # Solver's status is untouched
        assert result["status"] == "wrong"

    def test_handles_missing_rule_description(
            self, stub_learner, fake_train_examples, fake_test_cases):
        # rule_description may be absent if Phase 1 never produced one.
        result = {"status": "parse_error"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="puz42",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        call = Extender.return_value.propose_primitive.call_args
        entry = call.args[0] if call.args else call.kwargs["puzzle_entry"]
        assert entry["rule_description"] == ""

    def test_handles_empty_test_cases(
            self, stub_learner, fake_train_examples):
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="puz42",
                train_examples=fake_train_examples,
                test_cases=[],
                llm=stub_learner.llm,
            )

        call = Extender.return_value.propose_primitive.call_args
        entry = call.args[0] if call.args else call.kwargs["puzzle_entry"]
        assert entry["test_pair"] is None


# ---------------------------------------------------------------------------
# Default opt-out: result dict carries "extender": None when flag is off.
# ---------------------------------------------------------------------------

class TestDefaultBehavior:
    def test_extender_key_initialized_to_none(self):
        # We don't run solve_arc_iterative end-to-end here (heavy), but
        # the contract is: result always contains an "extender" slot,
        # which downstream batch tooling can rely on. This test asserts
        # the slot is present and defaults to None.
        from src.agents.arc_learner import ARCLearner
        import inspect
        src = inspect.getsource(ARCLearner.solve_arc_iterative)
        assert '"extender": None' in src, (
            "solve_arc_iterative result dict must initialize 'extender' "
            "to None so callers can rely on the key existing.")


# ---------------------------------------------------------------------------
# Persistence wired into the hook (cross-batch outcome log)
# ---------------------------------------------------------------------------


class TestBuildIterativePromptTokenCoercion:
    """Regression: history entries may contain non-string dsl_tokens (the LLM
    occasionally emits raw ints). _build_iterative_prompt must not raise.

    Crash signature before the fix:
        TypeError: sequence item N: expected str instance, int found
    Surfaced as result["status"] = "error" in solve_arc_iterative, masking
    what would otherwise be a clean "wrong" verdict (regression in failure
    mode). Seen in n=30 seed=42 batch on puzzle a740d043.
    """

    def test_int_in_dsl_tokens_does_not_raise(self, stub_learner):
        history = [{
            "iteration": 1,
            "best_score": 0.42,
            "dsl_tokens": ["op1", 42, "op3"],
            "sub_scores": {"consistency": 0.5, "structural": 0.6},
        }]
        # Should NOT raise TypeError. We don't assert on prompt content —
        # only that the build completes and produces a non-empty string.
        prompt = stub_learner._build_iterative_prompt(
            train_examples=[{"input": [[1]], "output": [[1]]}],
            test_input=[[1]],
            history=history,
            concept_hints=[],
            parallel_candidates=2,
        )
        assert isinstance(prompt, str) and prompt
        # The int got stringified into the rendered tokens block.
        assert "42" in prompt

    def test_test_nudge_loop_handles_int_tokens(self, stub_learner):
        # Second crash site: the test-nudge loop iterates dsl_tokens and
        # checks membership against DSL OPS. An int short-circuits the
        # membership check (False), but if a real op name happened to be
        # passed as an int-looking string it should still be detected after
        # str() coercion. Use a known DSL op name so we exercise the path.
        from src.transformers.dsl import OPS as _DSL_OPS
        op_name = next(iter(_DSL_OPS.keys()))
        # Mix in an int and the known op as both a string and as a non-str
        # to confirm neither path raises.
        history = [{
            "iteration": 1,
            "best_score": 0.3,
            "dsl_tokens": [99, op_name, 7],
            "sub_scores": {},
        }]
        prompt = stub_learner._build_iterative_prompt(
            train_examples=[{"input": [[0]], "output": [[0]]}],
            test_input=[[0]],
            history=history,
            concept_hints=[],
            parallel_candidates=1,
        )
        assert isinstance(prompt, str)
        # Test nudge fires because we named a real DSL op and best_score < 0.99.
        assert "TEST NUDGE" in prompt
        assert op_name in prompt


class TestHookPersistsOutcome:
    def test_happy_path_appends_record_to_log(
            self, stub_learner, fake_train_examples, fake_test_cases,
            tmp_path, monkeypatch):
        """A successful proposal lands in result["extender"] AND in the
        on-disk JSONL log. Cross-batch consumers rely on this."""
        log = tmp_path / "extender.jsonl"
        monkeypatch.setattr(
            "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
        result = {"status": "wrong", "rule_description": "tile then flip"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender:
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        # In-memory state still set
        assert result["extender"] == proposal.to_dict.return_value
        # Disk state appended
        assert log.exists()
        lines = log.read_text().strip().splitlines()
        assert len(lines) == 1
        import json as _json
        rec = _json.loads(lines[0])
        assert rec["puzzle_id"] == "abc123"

    def test_log_failure_does_not_break_hook_or_overwrite_result(
            self, stub_learner, fake_train_examples, fake_test_cases):
        """If record_proposal_outcome raises (disk full, permissions),
        the hook recovers — the proposal still lives in
        result["extender"], and the solver's verdict stays intact."""
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Extender, \
             patch(
                 "src.agents.learner_extender.record_proposal_outcome",
                 side_effect=OSError("disk full")):
            Extender.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result,
                puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases,
                llm=stub_learner.llm,
            )

        # Proposal in in-memory result; status NOT clobbered to hook_error
        assert result["extender"] == proposal.to_dict.return_value
        assert result["status"] == "wrong"
