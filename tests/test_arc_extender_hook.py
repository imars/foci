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


# ---------------------------------------------------------------------------
# Auto-apply path: opt-in mid-batch source-file mutation
# ---------------------------------------------------------------------------

class TestAutoApplyViable:
    """Tests for the in-batch auto-apply feature.

    Default-off: a viable proposal lands only when the caller passes
    auto_apply_viable=True. Even then, an in-batch sanity sweep against
    a held-out sample of corpus puzzles must come back clean before the
    proposal is written to disk and the result flipped to correct.
    """

    def test_default_off_does_not_call_auto_apply(
            self, stub_learner, fake_train_examples, fake_test_cases):
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Ext, \
             patch.object(
                 stub_learner, "_auto_apply_proposal") as mock_auto:
            Ext.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result, puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases, llm=stub_learner.llm,
            )

        mock_auto.assert_not_called()

    def test_opt_in_skipped_when_proposal_not_viable(
            self, stub_learner, fake_train_examples, fake_test_cases):
        """Even with auto_apply_viable=True, a partial-match proposal
        (solves_training=False) does NOT trigger the apply path."""
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal(matches=1, total=2)
        assert proposal.solves_training is False

        with patch("src.agents.learner_extender.LearnerExtender") as Ext, \
             patch.object(
                 stub_learner, "_auto_apply_proposal") as mock_auto:
            Ext.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result, puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases, llm=stub_learner.llm,
                auto_apply_viable=True,
            )

        mock_auto.assert_not_called()

    def test_opt_in_invokes_auto_apply_when_viable(
            self, stub_learner, fake_train_examples, fake_test_cases):
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal()
        assert proposal.solves_training is True

        with patch("src.agents.learner_extender.LearnerExtender") as Ext, \
             patch.object(
                 stub_learner, "_auto_apply_proposal") as mock_auto:
            Ext.return_value.propose_primitive.return_value = proposal
            stub_learner._run_extender_hook(
                result=result, puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases, llm=stub_learner.llm,
                auto_apply_viable=True,
            )

        mock_auto.assert_called_once()

    def test_auto_apply_exception_does_not_break_batch(
            self, stub_learner, fake_train_examples, fake_test_cases):
        """A crash inside _auto_apply_proposal (apply_proposal raises,
        disk write fails, …) must NOT clobber result["extender"] or
        re-raise — the batch keeps moving."""
        result = {"status": "wrong", "rule_description": "x"}
        proposal = _mk_proposal()

        with patch("src.agents.learner_extender.LearnerExtender") as Ext, \
             patch.object(
                 stub_learner, "_auto_apply_proposal",
                 side_effect=RuntimeError("boom")):
            Ext.return_value.propose_primitive.return_value = proposal
            # Must NOT raise.
            stub_learner._run_extender_hook(
                result=result, puzzle_id="abc123",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases, llm=stub_learner.llm,
                auto_apply_viable=True,
            )

        # Proposal still recorded; solver verdict not flipped to error.
        assert result["extender"] == proposal.to_dict.return_value
        assert result["status"] == "wrong"

    def test_auto_apply_flips_result_when_test_passes(
            self, stub_learner, tmp_path, monkeypatch):
        """Happy path of _auto_apply_proposal:
          - in-batch sanity sweep is empty (no held-out IDs)
          - apply_proposal returns applied=True
          - apply_detector returns applied=True
          - _run_on_test returns True for the source puzzle
        Result must flip to correct + model_used + best_score=1.0.
        """
        from src.agents.learner_extender import PrimitiveProposal

        # Real PrimitiveProposal so .solves_training works as a property.
        proposal = PrimitiveProposal(
            puzzle_id="abc123",
            name="fake_op",
            search_space=[{}],
            code=(
                "def _op_fake(grid, params):\n"
                "    return grid\n"
            ),
            status="evaluated", train_matches=2, train_total=2,
        )
        assert proposal.solves_training

        # Skip the held-out sweep entirely by pointing IDs file at empty.
        ids_file = tmp_path / "arc_training_ids.json"
        ids_file.write_text("[]")
        # Run from tmp_path so the relative `data/arc_training_ids.json`
        # path inside _auto_apply_proposal resolves to our empty file.
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "arc_training_ids.json").write_text("[]")
        monkeypatch.chdir(tmp_path)

        result = {"status": "wrong", "extender": None}
        test_cases = [{"input": [[1, 0]], "output": [[1, 0]]}]

        # Stub the apply machinery: pretend it succeeded with a no-op
        # rewrite of dsl.py / arc_learner.py (we don't want to rewrite
        # the real source files in a unit test).
        applied_dsl = {
            "applied": True, "op_name": "fake",
            "new_content": "# touched by test\n",
            "original_content": "", "error": "",
        }
        applied_det = {
            "applied": True, "detector_name": "_solve_fake_puzzle",
            "new_content": "# touched by test\n",
            "original_content": "", "error": "",
        }
        with patch("src.agents.learner_extender.apply_proposal",
                    return_value=applied_dsl), \
             patch("src.agents.learner_extender.apply_detector",
                    return_value=applied_det), \
             patch("src.agents.learner_extender._run_on_test",
                    return_value=True):
            # Need src/transformers and src/agents directories so the
            # write_text calls don't ENOENT.
            (tmp_path / "src" / "transformers").mkdir(parents=True)
            (tmp_path / "src" / "agents").mkdir(parents=True)
            (tmp_path / "src" / "transformers" / "dsl.py").write_text(
                "# original\n")
            (tmp_path / "src" / "agents" / "arc_learner.py").write_text(
                "# original\n")
            stub_learner._auto_apply_proposal(
                proposal=proposal, result=result,
                puzzle_id="abc123", test_cases=test_cases,
            )

        assert result["status"] == "correct"
        assert result["model_used"] == "auto-extender:fake"
        assert result["best_score"] == 1.0
        # File writes happened
        assert (tmp_path / "src" / "transformers"
                / "dsl.py").read_text() == "# touched by test\n"
        assert (tmp_path / "src" / "agents"
                / "arc_learner.py").read_text() == "# touched by test\n"

    def test_auto_apply_blocked_when_sweep_finds_regression(
            self, stub_learner, tmp_path, monkeypatch):
        """If the in-batch sanity sweep finds a puzzle where the
        proposal fires (training_match=True) but produces wrong test
        output, the apply MUST be blocked — no file writes, result
        unchanged."""
        from src.agents.learner_extender import PrimitiveProposal

        proposal = PrimitiveProposal(
            puzzle_id="abc123", name="fake_op", search_space=[{}],
            code="def _op_fake(grid, params):\n    return grid\n",
            status="evaluated", train_matches=2, train_total=2,
        )

        # Held-out pool with one puzzle ID we'll mark as regression.
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "arc_training_ids.json").write_text(
            '["regress_pid"]')
        monkeypatch.chdir(tmp_path)

        # Stub the store to return a fake puzzle for regress_pid.
        from src.runtime import arc_data_store
        fake_store = MagicMock()
        fake_store.get_puzzle.return_value = {
            "train": [{"input": [[1]], "output": [[1]]}],
            "test": [{"input": [[1]], "output": [[2]]}],
        }
        monkeypatch.setattr(
            arc_data_store, "get_store", lambda: fake_store)

        # Sanity sweep: code "fires" (matches training) but test fails.
        with patch("src.agents.learner_extender._evaluate_code",
                    return_value=("evaluated", "", 1, 1, "_op_fake", [])), \
             patch("src.agents.learner_extender._run_on_test",
                    return_value=False), \
             patch("src.agents.learner_extender.apply_proposal") as ap, \
             patch("src.agents.learner_extender.apply_detector") as ad:
            result = {"status": "wrong", "extender": None}
            stub_learner._auto_apply_proposal(
                proposal=proposal, result=result,
                puzzle_id="abc123",
                test_cases=[{"input": [[1]], "output": [[1]]}],
            )

            ap.assert_not_called()
            ad.assert_not_called()

        assert result["status"] == "wrong"


# ---------------------------------------------------------------------------
# Stagnation: hook routes a stagnated stub cleanly with no log write.
# ---------------------------------------------------------------------------


class TestHookHandlesStagnated:
    def test_stagnated_proposal_not_persisted_and_no_exception(
            self, stub_learner, fake_train_examples, fake_test_cases,
            tmp_path, monkeypatch):
        """When propose_primitive returns a stagnated stub, the hook:
          - sets result["extender"] to the stub's dict
          - does NOT write to the persistence log (would poison reads)
          - does NOT raise
          - does NOT trigger auto-apply (solves_training is False)
        """
        log = tmp_path / "extender.jsonl"
        monkeypatch.setattr(
            "src.agents.learner_extender._DEFAULT_PROPOSAL_LOG", log)
        result = {"status": "wrong", "rule_description": ""}

        # Build a stagnated stub identical to what _detect_stagnation
        # produces — status="stagnated", solves_training False.
        stagnated = _mk_proposal(
            status="stagnated", matches=1, total=3,
            name="", attempts=0, elapsed=0.0)
        stagnated.solves_training = False

        with patch("src.agents.learner_extender.LearnerExtender") as Ext, \
             patch(
                 "src.agents.learner_extender.record_proposal_outcome"
             ) as mock_record, \
             patch.object(
                 stub_learner, "_auto_apply_proposal") as mock_auto:
            Ext.return_value.propose_primitive.return_value = stagnated
            stub_learner._run_extender_hook(
                result=result, puzzle_id="stuck_pid",
                train_examples=fake_train_examples,
                test_cases=fake_test_cases, llm=stub_learner.llm,
                auto_apply_viable=True,
            )

        # Result carries the stub
        assert result["extender"] == stagnated.to_dict.return_value
        assert result["extender"]["status"] == "stagnated"
        # NOT logged — meta-decisions about whether to run the proposer
        # must not pollute the proposal-outcome log.
        mock_record.assert_not_called()
        assert not log.exists()
        # Auto-apply is gated on solves_training, which is False for a
        # stagnated stub — confirm it never fires.
        mock_auto.assert_not_called()
        # Solver verdict untouched
        assert result["status"] == "wrong"
