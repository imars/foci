"""Training outsourcing layer.

Routes training jobs to free-tier providers (Lightning Studios, Kaggle,
GitHub Actions) with a local fallback. Cache keyed by (code + data +
config) hash so identical re-runs hit cache instead of re-training.
Consumption tracking per (provider, month) so the router respects
free-tier budgets.

Public surface:
    from src.training import TrainingJob, get_router
    router = get_router()
    artifact_path = router.run(job)

Current state (2026-04-16):
    - LocalProvider: working end-to-end via a dispatch table
    - LightningProvider: stubbed; needs LIGHTNING_API_KEY
    - KaggleProvider:   stubbed; needs KAGGLE_USERNAME + KAGGLE_KEY
    - GitHubActionsProvider: stubbed; needs workflow file
"""

from .job import TrainingJob
from .cache import TrainingCache
from .consumption import ConsumptionTracker
from .router import ProviderRouter, get_router

__all__ = [
    "TrainingJob",
    "TrainingCache",
    "ConsumptionTracker",
    "ProviderRouter",
    "get_router",
]
