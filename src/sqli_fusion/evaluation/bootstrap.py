"""Seed-averaged-delta cluster block bootstrap, Holm-Bonferroni & NI gate (Step 5)."""

from __future__ import annotations

from typing import Any


def seed_averaged_delta_cluster_bootstrap(
    per_seed_records: dict[int, dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Average per-seed metric differences inside each cluster bootstrap resample."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.4.")


def holm_bonferroni(p_values: dict[str, float], *, alpha: float = 0.05) -> dict[str, Any]:
    """Apply Holm-Bonferroni step-down adjustment to one p-value per endpoint."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.4.")


def check_non_inferiority_tpr(
    lower_ci_delta_tpr: float,
    *,
    margin: float = -0.01,
) -> bool:
    """Verify 95% lower CI bound of delta TPR(tau*) >= margin (default -0.01)."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.4.")


__all__ = [
    "check_non_inferiority_tpr",
    "holm_bonferroni",
    "seed_averaged_delta_cluster_bootstrap",
]
