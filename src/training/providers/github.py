"""GitHubActionsProvider — dispatches a workflow on the repo's runners.

Free tier: 2000 minutes/month (private repo) or unlimited (public).
Requires: GITHUB_TOKEN with workflow-dispatch scope, `.github/workflows/
train-remote.yml` committed in the repo.

CPU-only — GitHub Actions free tier doesn't provide GPUs. Use for
tasks where CPU is fine (small seq2seq, screener fleet retrains, data
prep, evaluation sweeps).

Round trip:
  1. Ensure the training data file is committed (GitHub needs it in
     the repo to fetch during the workflow run)
  2. `gh workflow run train-remote.yml` with job config as inputs
  3. Poll `gh run list --workflow=train-remote.yml` for the new run
  4. Wait for completion, download artifact via `gh run download`

Configure:
  1. Create a PAT with `repo` + `workflow` scopes, or use the
     repo's built-in GITHUB_TOKEN inside an Actions context
  2. Install `gh` CLI: https://cli.github.com/
  3. `gh auth login`
  4. Commit .github/workflows/train-remote.yml (see docs/ for
     template when this provider goes live)

Friction: training data must be committed to the repo for the
workflow to see it. For large corpora, consider using Git LFS or
pushing to a release asset instead.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from ..job import TrainingJob
from .base import TrainingProvider, ProviderUnavailable


class GitHubActionsProvider(TrainingProvider):
    name = "github"

    def __init__(self,
                  monthly_budget_hours: float = 33.0,
                  workflow_file: str = ".github/workflows/train-remote.yml") -> None:
        # 2000 free minutes/month on private repos ≈ 33 hours
        self._budget = monthly_budget_hours
        self._workflow_file = workflow_file

    def available(self) -> bool:
        if shutil.which("gh") is None:
            return False
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        if not (project_root / self._workflow_file).exists():
            return False
        return True

    def supports_gpu(self) -> bool:
        return False

    def monthly_budget_hours(self) -> float:
        return self._budget

    def run(self, job: TrainingJob) -> Path:
        if not self.available():
            raise ProviderUnavailable(
                f"GitHubActionsProvider: either `gh` CLI missing, "
                f"or {self._workflow_file} not committed")

        # Skeleton — real wiring once the workflow file lands.
        # The shape: `gh workflow run`, poll for completion,
        # `gh run download`.
        #
        # config_json = json.dumps(job.config)
        # subprocess.run([
        #     "gh", "workflow", "run", Path(self._workflow_file).name,
        #     "-f", f"job_name={job.name}",
        #     "-f", f"config={config_json}",
        #     "-f", f"cache_key={job.cache_key()}",
        # ], check=True)
        # # Poll for the new run
        # ...
        # subprocess.run([
        #     "gh", "run", "download", run_id, "-n", "model-artifact",
        #     "-D", str(output_dir),
        # ], check=True)

        raise ProviderUnavailable(
            "GitHubActionsProvider: run() not yet implemented. "
            "Create .github/workflows/train-remote.yml and complete "
            "the TODO in src/training/providers/github.py")
