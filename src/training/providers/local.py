"""LocalProvider — runs training on the invoking machine.

The fallback provider. Always available, CPU-only (we don't assume
a local GPU; if you have one, add a LocalGPUProvider variant later).

Training logic is keyed on job.name through a dispatch table. Adding
a new trainable model means adding an entry to _LOCAL_RUNNERS — the
runner function takes a TrainingJob and returns a path to the
trained artifact.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict

from ..job import TrainingJob
from .base import TrainingProvider


def _run_concept_seq2seq(job: TrainingJob) -> Path:
    """Wrap the existing ConceptSeq2Seq training entry point."""
    from src.transformers.concept_seq2seq import (
        Seq2SeqConfig, run_experiment, load_training_data,
    )
    # Config is already a dict on the job; rebuild the dataclass
    config = Seq2SeqConfig(**{
        k: v for k, v in job.config.items()
        if k in Seq2SeqConfig.__dataclass_fields__
    })
    examples = load_training_data(encoder_type=config.encoder_type)
    record = run_experiment(
        config, examples,
        notes=job.metadata.get("notes", "via LocalProvider"),
    )
    # record is an ExperimentRecord dataclass (not a dict)
    model_path = getattr(record, "model_path", None)
    if not model_path:
        raise RuntimeError(
            "run_experiment did not return a model_path — "
            "can't cache artifact")
    return Path(model_path)


# Dispatch table — add new trainables here as they become outsource-able
_LOCAL_RUNNERS: Dict[str, Callable[[TrainingJob], Path]] = {
    "concept_seq2seq": _run_concept_seq2seq,
}


class LocalProvider(TrainingProvider):
    name = "local"

    def available(self) -> bool:
        return True

    def supports_gpu(self) -> bool:
        # Conservative default: assume no local GPU.
        # Override in a subclass if you have one configured.
        return False

    def monthly_budget_hours(self) -> float:
        return float("inf")

    def run(self, job: TrainingJob) -> Path:
        runner = _LOCAL_RUNNERS.get(job.name)
        if runner is None:
            raise RuntimeError(
                f"LocalProvider: no runner registered for job "
                f"{job.name!r}. Add an entry to _LOCAL_RUNNERS in "
                f"src/training/providers/local.py")
        start = time.time()
        artifact = runner(job)
        elapsed = time.time() - start
        # Attach elapsed to job metadata for router consumption-tracking
        job.metadata["_elapsed_s"] = elapsed
        return artifact
