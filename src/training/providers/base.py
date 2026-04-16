"""Abstract TrainingProvider — contract every provider implementation honors.

A provider is a runnable compute target for training jobs. The router
picks one per job based on capability (GPU vs CPU), availability
(credentials present, service reachable), and remaining monthly budget.

Implementations live in sibling modules (local.py, lightning.py, etc).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from ..job import TrainingJob


class ProviderUnavailable(RuntimeError):
    """Raised when a provider can't be used right now (missing creds,
    network down, etc). The router should skip to the next provider."""


class ProviderBudgetExceeded(RuntimeError):
    """Raised when the monthly free-tier budget is exhausted. The
    router should skip this provider for this billing cycle."""


class TrainingProvider(ABC):
    """Abstract contract for a training compute target."""

    name: str = "abstract"

    @abstractmethod
    def available(self) -> bool:
        """True if this provider can be invoked right now (credentials
        set, service reachable). Cheap check — don't make network calls
        unless cheap, since the router calls this repeatedly."""

    @abstractmethod
    def supports_gpu(self) -> bool:
        """Does this provider give us GPU compute? Router uses this to
        filter out CPU-only providers for GPU-requiring jobs."""

    @abstractmethod
    def monthly_budget_hours(self) -> float:
        """Monthly free-tier allowance in hours. Return float("inf")
        for unbounded (local provider, or paid tier)."""

    @abstractmethod
    def run(self, job: TrainingJob) -> Path:
        """Execute the training job. Return a path to the trained
        artifact (on local disk, already downloaded if it was remote).

        Should raise ProviderUnavailable or ProviderBudgetExceeded
        when appropriate. Any other exception propagates as a run
        failure — the router will NOT auto-fall-back on arbitrary
        exceptions (we want loud failures, not silent substitution)."""
