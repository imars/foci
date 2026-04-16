"""LightningProvider — Lightning AI Jobs API.

Free tier: 22 GPU-hours/month (Studio Basic).
Requires: LIGHTNING_API_KEY environment variable.
SDK dependency: `lightning_sdk` (optional install).

Submits a training job to Lightning's hosted GPU fleet, polls for
completion, downloads the trained artifact. Fully automatic once
the API key is set.

Configure:
  1. Create Lightning AI account: https://lightning.ai/
  2. Generate API token: account settings → API tokens
  3. Export LIGHTNING_API_KEY=<token>
  4. Install SDK: `pip install lightning_sdk` (or add to requirements)
  5. Flip the provider's 'enabled' default to True, or pass
     enabled=True at construction

Until then, `available()` returns False and the router skips this
provider cleanly.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from ..job import TrainingJob
from .base import TrainingProvider, ProviderUnavailable


class LightningProvider(TrainingProvider):
    name = "lightning"

    def __init__(self,
                  monthly_budget_hours: float = 22.0,
                  api_key_env: str = "LIGHTNING_API_KEY") -> None:
        self._budget = monthly_budget_hours
        self._api_key_env = api_key_env

    def available(self) -> bool:
        if not os.environ.get(self._api_key_env):
            return False
        # SDK import must succeed
        try:
            import lightning_sdk  # noqa: F401
        except ImportError:
            return False
        return True

    def supports_gpu(self) -> bool:
        return True

    def monthly_budget_hours(self) -> float:
        return self._budget

    def run(self, job: TrainingJob) -> Path:
        if not self.available():
            raise ProviderUnavailable(
                f"LightningProvider: {self._api_key_env} not set or "
                f"lightning_sdk not installed")

        # Skeleton — real submission wiring goes here once creds arrive.
        # The shape: package code + data, submit via lightning_sdk.Job,
        # poll status, download artifact.
        #
        # import lightning_sdk
        # sdk = lightning_sdk.Lightning(api_key=os.environ[self._api_key_env])
        # remote_job = sdk.submit_job(
        #     code_paths=job.code_paths,
        #     data_path=job.data_path,
        #     entrypoint="python -m src.transformers.concept_seq2seq train",
        #     config=job.config,
        #     gpu=True,
        # )
        # while not remote_job.done():
        #     time.sleep(30)
        # local_artifact = remote_job.download_artifact("model.pth")
        # job.metadata["_elapsed_s"] = remote_job.elapsed_s
        # return Path(local_artifact)

        raise ProviderUnavailable(
            "LightningProvider: run() not yet implemented. "
            "Set LIGHTNING_API_KEY and complete the TODO in "
            "src/training/providers/lightning.py")
