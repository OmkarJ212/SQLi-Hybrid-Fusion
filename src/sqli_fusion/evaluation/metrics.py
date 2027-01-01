"""Matched-FPR, transferred tau*, hard-negative FPR, and per-tamper metrics (Step 5)."""

from __future__ import annotations

from typing import Any


def compute_slice_metrics(
    logits: Any,
    labels: Any,
    *,
    tau_star: float,
    matched_fpr_targets: tuple[float, ...] = (0.005, 0.01),
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Recall@FPR, TPR@tau*, FPR@tau*, and F1@tau*."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.4.")


def compute_per_tamper_breakdown(df_preds: Any) -> Any:
    """Break down Recall@1%FPR and F1 across trivial vs. hard families and techniques."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.4.")


__all__ = ["compute_per_tamper_breakdown", "compute_slice_metrics"]
