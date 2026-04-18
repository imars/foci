"""GitHubActionsProvider — dispatches a workflow on the repo's runners.

Free tier: 2000 minutes/month (private repo) or unlimited (public).
Requires: `.github/workflows/train-remote.yml` committed & PUSHED,
`gh` CLI installed and authenticated (via `gh auth login` or
GH_TOKEN env var).

CPU-only — GitHub Actions free tier doesn't provide GPUs. Use for
tasks where CPU is fine (small seq2seq, screener fleet retrains,
data prep, evaluation sweeps).

Round trip:
  1. `gh workflow run train-remote.yml -f job_name=... -f cache_key=...
     -f epochs=... -f d_model=... ...`
  2. Poll `gh run list --json ...` to find the triggered run by
     matching the cache_key in the display title (set via run-name
     in the workflow YAML)
  3. Poll `gh run view <id> --json status,conclusion` until the run
     finishes; raise on failure conclusion
  4. `gh run download <id> -n model-<cache_key> -D <tmp>` to fetch
     the uploaded artifact, then return the .pth path

Configure:
  1. Commit + push .github/workflows/train-remote.yml (or just
     commit it — the available() check only verifies local presence)
  2. Install gh CLI: https://cli.github.com/
  3. `gh auth login` (or export GH_TOKEN in CI contexts)
  4. Ensure Actions are enabled on the repo

The self-contained workflow fetches ARC puzzle data and regenerates
the training corpus, so no data transfer from the caller is needed.
Slower than Lightning (~2 min data fetch overhead per run) but free.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from ..job import TrainingJob
from .base import TrainingProvider, ProviderUnavailable


_POLL_INTERVAL_S = 10.0
_DISPATCH_TIMEOUT_S = 120.0     # time to find the dispatched run
_RUN_TIMEOUT_S = 3600.0         # max wait for completion (1h)


class GitHubActionsProvider(TrainingProvider):
    name = "github"

    def __init__(self,
                  monthly_budget_hours: float = 33.0,
                  workflow_file: str = ".github/workflows/train-remote.yml"
                  ) -> None:
        # 2000 free minutes/month on private repos ≈ 33 hours
        self._budget = monthly_budget_hours
        self._workflow_file = workflow_file

    # ------------------------------------------------------------------ #
    # Availability
    # ------------------------------------------------------------------ #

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

    # ------------------------------------------------------------------ #
    # Dispatch
    # ------------------------------------------------------------------ #

    def run(self, job: TrainingJob) -> Path:
        if not self.available():
            raise ProviderUnavailable(
                f"GitHubActionsProvider: either `gh` CLI missing, "
                f"or {self._workflow_file} not committed")

        workflow = Path(self._workflow_file).name
        cache_key = job.cache_key()
        start = time.time()

        # --- 1. Dispatch ---
        dispatch_args = self._build_workflow_inputs(job)
        print(
            f"→ [github] gh workflow run {workflow} "
            f"({len(dispatch_args) // 2} inputs)"
        )
        try:
            subprocess.run(
                ["gh", "workflow", "run", workflow, *dispatch_args],
                check=True, capture_output=True, text=True, timeout=30,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"gh workflow run failed: {e.stderr or e.stdout}")

        # --- 2. Find the triggered run by matching cache_key ---
        run_id = self._find_run(workflow, cache_key)
        print(f"→ [github] found run id={run_id} for cache_key={cache_key}")

        # --- 3. Wait for completion ---
        conclusion = self._wait_for_completion(run_id)
        if conclusion != "success":
            raise RuntimeError(
                f"GitHub Actions run {run_id} ended with "
                f"conclusion={conclusion!r}")

        # --- 4. Download artifact ---
        out_dir = Path(tempfile.mkdtemp(prefix=f"gh-train-{cache_key}-"))
        artifact_name = f"model-{cache_key}"
        try:
            subprocess.run(
                ["gh", "run", "download", str(run_id),
                 "--name", artifact_name, "--dir", str(out_dir)],
                check=True, capture_output=True, text=True, timeout=120,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"gh run download failed: {e.stderr or e.stdout}")

        pth_files = list(out_dir.rglob("*.pth"))
        if not pth_files:
            raise RuntimeError(
                f"No .pth artifact found in downloaded {out_dir}")
        artifact = pth_files[0]

        elapsed = time.time() - start
        job.metadata["_elapsed_s"] = elapsed
        job.metadata["_github_run_id"] = run_id
        return artifact

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _build_workflow_inputs(self, job: TrainingJob) -> list:
        """Translate job.config into `-f key=value` arg pairs for gh."""
        c = job.config
        pairs = [
            ("job_name", job.name),
            ("cache_key", job.cache_key()),
            ("epochs", str(c.get("epochs", 50))),
            ("d_model", str(c.get("d_model", 32))),
            ("nhead", str(c.get("nhead", 2))),
            ("enc_layers", str(c.get("enc_layers", 1))),
            ("dec_layers", str(c.get("dec_layers", 1))),
            ("batch_size", str(c.get("batch_size", 16))),
            ("learning_rate", str(c.get("learning_rate", 1e-3))),
            ("max_seq_len", str(c.get("max_seq_len", 16))),
            ("dropout", str(c.get("dropout", 0.1))),
            ("encoder_type", str(c.get("encoder_type", "row"))),
        ]
        out = []
        for k, v in pairs:
            out.extend(["-f", f"{k}={v}"])
        return out

    def _find_run(self, workflow: str, cache_key: str) -> int:
        """Poll `gh run list` until a run with our cache_key appears."""
        deadline = time.time() + _DISPATCH_TIMEOUT_S
        while time.time() < deadline:
            try:
                result = subprocess.run(
                    ["gh", "run", "list",
                     "--workflow", workflow,
                     "--json", "databaseId,displayTitle,status",
                     "--limit", "20"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"gh run list failed: {e.stderr or e.stdout}")
            try:
                runs = json.loads(result.stdout)
            except json.JSONDecodeError:
                runs = []
            for r in runs:
                title = r.get("displayTitle") or ""
                if cache_key in title:
                    return int(r["databaseId"])
            time.sleep(2)
        raise RuntimeError(
            f"Timed out waiting for dispatched run with cache_key="
            f"{cache_key} (workflow={workflow})")

    def _wait_for_completion(self, run_id: int) -> str:
        """Poll until the run finishes. Returns the conclusion string."""
        deadline = time.time() + _RUN_TIMEOUT_S
        last_status = None
        while time.time() < deadline:
            try:
                result = subprocess.run(
                    ["gh", "run", "view", str(run_id),
                     "--json", "status,conclusion"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"gh run view failed: {e.stderr or e.stdout}")
            data = json.loads(result.stdout)
            status = data.get("status", "")
            conclusion = data.get("conclusion", "")
            if status != last_status:
                print(f"→ [github] run {run_id} status={status}")
                last_status = status
            if status == "completed":
                return conclusion or "unknown"
            time.sleep(_POLL_INTERVAL_S)
        raise RuntimeError(
            f"GitHub Actions run {run_id} did not complete within "
            f"{_RUN_TIMEOUT_S}s")
