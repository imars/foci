"""KaggleProvider — Kaggle Notebook Kernels via the kaggle CLI.

Free tier: 30 GPU-hours/week (T4 or P100), budget tracked monthly
at ~130 hours to be safe on the cap.
Requires: KAGGLE_USERNAME + KAGGLE_KEY environment variables, or
~/.kaggle/kaggle.json config.
CLI dependency: `kaggle` (optional install).

Round trip:
  1. Generate a notebook stub that loads the training data, runs
     the trainer, saves artifacts to /kaggle/working/
  2. `kaggle kernels push` the notebook
  3. Poll `kaggle kernels status` until complete
  4. `kaggle kernels output` to download artifacts

Configure:
  1. Create Kaggle account: https://kaggle.com/
  2. API token: account → settings → "Create New API Token" → kaggle.json
  3. Either put kaggle.json in ~/.kaggle/, OR export:
       KAGGLE_USERNAME=<your_username>
       KAGGLE_KEY=<your_api_key>
  4. Install CLI: `pip install kaggle`

Friction to be aware of: training data needs to be uploaded as a
Kaggle dataset first (or embedded in the notebook, size-permitting).
Round-trip is slower than Lightning — 5-10 min overhead for kernel
startup + data fetch + download — so use for longer training jobs
where the overhead amortizes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..job import TrainingJob
from .base import TrainingProvider, ProviderUnavailable


class KaggleProvider(TrainingProvider):
    name = "kaggle"

    def __init__(self,
                  monthly_budget_hours: float = 120.0) -> None:
        # Conservative: Kaggle is 30 GPU-hrs/week = ~130/month;
        # leave some headroom for the weekly rollover timing
        self._budget = monthly_budget_hours

    def available(self) -> bool:
        # Env vars OR kaggle.json present
        has_env = (os.environ.get("KAGGLE_USERNAME")
                   and os.environ.get("KAGGLE_KEY"))
        has_json = (Path.home() / ".kaggle" / "kaggle.json").exists()
        if not (has_env or has_json):
            return False
        if shutil.which("kaggle") is None:
            return False
        return True

    def supports_gpu(self) -> bool:
        return True

    def monthly_budget_hours(self) -> float:
        return self._budget

    def run(self, job: TrainingJob) -> Path:
        if not self.available():
            raise ProviderUnavailable(
                "KaggleProvider: credentials (KAGGLE_USERNAME+KAGGLE_KEY "
                "or ~/.kaggle/kaggle.json) not found, or `kaggle` CLI "
                "not installed")

        # Skeleton — real submission wiring goes here once creds arrive.
        # The shape: generate kernel-metadata.json + notebook.ipynb,
        # `kaggle kernels push`, poll status, `kaggle kernels output`
        # to fetch the artifact.
        #
        # kernel_dir = Path(f"/tmp/kaggle_kernel_{job.cache_key()}")
        # _generate_kernel(kernel_dir, job)
        # subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel_dir)],
        #                check=True)
        # kernel_slug = f"{os.environ['KAGGLE_USERNAME']}/{job.name}-{job.cache_key()}"
        # while True:
        #     result = subprocess.run(
        #         ["kaggle", "kernels", "status", kernel_slug],
        #         capture_output=True, text=True, check=True)
        #     if "complete" in result.stdout:
        #         break
        #     if "error" in result.stdout:
        #         raise RuntimeError(f"kaggle kernel failed: {result.stdout}")
        #     time.sleep(30)
        # subprocess.run(
        #     ["kaggle", "kernels", "output", kernel_slug,
        #      "-p", str(kernel_dir / "output")],
        #     check=True)
        # job.metadata["_elapsed_s"] = ...
        # return kernel_dir / "output" / "model.pth"

        raise ProviderUnavailable(
            "KaggleProvider: run() not yet implemented. "
            "Set KAGGLE_USERNAME + KAGGLE_KEY, install `kaggle` CLI, "
            "and complete the TODO in "
            "src/training/providers/kaggle.py")
