"""ProviderRouter — picks a provider per job and handles cache + consumption.

Flow per job:
  1. Compute cache_key. If cache has it, return cached artifact (0 compute).
  2. For each provider in priority order:
     a. available() — credentials + reachability
     b. supports_gpu() if job.needs_gpu
     c. budget: monthly_budget_hours() - tracker.monthly_used >= estimated
     d. dispatch via provider.run(job)
     e. on success: cache artifact + record consumption; return cached path
  3. If no provider works, raise RuntimeError.

Deliberately simple for v1 — no retry, no parallel dispatch, no async.
Synchronous, blocking, one job at a time. We can add complexity later
once the basic cache-and-route loop is exercised in anger.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from .cache import TrainingCache
from .consumption import ConsumptionTracker
from .job import TrainingJob
from .providers.base import (
    TrainingProvider, ProviderUnavailable, ProviderBudgetExceeded,
)
from .providers.local import LocalProvider
from .providers.lightning import LightningProvider
from .providers.kaggle import KaggleProvider
from .providers.github import GitHubActionsProvider


class ProviderRouter:
    def __init__(self,
                  providers: Optional[List[TrainingProvider]] = None,
                  cache: Optional[TrainingCache] = None,
                  tracker: Optional[ConsumptionTracker] = None) -> None:
        # Default priority order:
        #   Lightning — cleanest automatic API, 22 GPU-hrs/month free
        #   Kaggle    — most free GPU hours but slower round-trip
        #   GitHub    — CPU only, always available when workflow exists
        #   Local     — fallback
        # Providers whose available() returns False are skipped at
        # dispatch time, so this default is safe even when creds
        # aren't set yet (they just fall through to local).
        self.providers = providers if providers is not None else [
            LightningProvider(),
            KaggleProvider(),
            GitHubActionsProvider(),
            LocalProvider(),
        ]
        self.cache = cache or TrainingCache()
        self.tracker = tracker or ConsumptionTracker()

    def run(self, job: TrainingJob,
             force_rerun: bool = False,
             prefer: Optional[str] = None) -> Path:
        """Run the job, honoring the cache unless force_rerun=True.

        prefer: name of a specific provider to try first. Falls back
        to priority order if that provider can't take the job.
        """
        cache_key = job.cache_key()

        if not force_rerun:
            cached = self.cache.get(cache_key)
            if cached is not None:
                print(
                    f"🎯 [training] cache hit {cache_key} for "
                    f"{job.name} (from {cached.provider}, "
                    f"{cached.elapsed_s:.1f}s when originally run)"
                )
                return cached.artifact_path

        ordered = self._order_providers(prefer)
        attempts: List[str] = []

        for p in ordered:
            attempts.append(p.name)
            try:
                if not p.available():
                    print(
                        f"→ [training] {p.name} unavailable "
                        f"(credentials or service not ready)")
                    continue
                if job.needs_gpu and not p.supports_gpu():
                    print(f"→ [training] {p.name} skipped (CPU-only)")
                    continue
                budget = p.monthly_budget_hours()
                used = self.tracker.monthly_used_hours(p.name)
                if budget - used < job.estimated_hours:
                    print(
                        f"→ [training] {p.name} budget exhausted "
                        f"({used:.1f}/{budget:.1f}h used this month)")
                    continue
                print(
                    f"→ [training] dispatching {job.name} to {p.name} "
                    f"(budget {budget - used:.1f}h remaining)"
                )
                artifact = p.run(job)
                elapsed = float(job.metadata.get("_elapsed_s", 0.0))
                entry = self.cache.put(
                    cache_key=cache_key,
                    job_name=job.name,
                    artifact_src=artifact,
                    provider=p.name,
                    elapsed_s=elapsed,
                    config=job.config,
                )
                self.tracker.record(
                    provider=p.name,
                    job_name=job.name,
                    elapsed_s=elapsed,
                    cache_key=cache_key,
                )
                print(
                    f"✅ [training] {job.name} completed on {p.name} "
                    f"in {elapsed:.1f}s, cached as {cache_key}"
                )
                return entry.artifact_path
            except ProviderUnavailable as e:
                print(f"⚠️ [training] {p.name}: {e}")
                continue
            except ProviderBudgetExceeded as e:
                print(f"⚠️ [training] {p.name}: {e}")
                continue

        raise RuntimeError(
            f"[training] no provider could run {job.name} "
            f"(attempted: {attempts})"
        )

    def _order_providers(
            self, prefer: Optional[str] = None) -> List[TrainingProvider]:
        if prefer is None:
            return list(self.providers)
        preferred = [p for p in self.providers if p.name == prefer]
        others = [p for p in self.providers if p.name != prefer]
        return preferred + others


# Singleton so the CLI and agents share one router + cache + tracker
_router_instance: Optional[ProviderRouter] = None


def get_router() -> ProviderRouter:
    global _router_instance
    if _router_instance is None:
        _router_instance = ProviderRouter()
    return _router_instance
