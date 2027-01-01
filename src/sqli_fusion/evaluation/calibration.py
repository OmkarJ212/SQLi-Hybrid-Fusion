"""Threshold selection (1.0% Val FPR), Platt scaling, and late-fusion stack (Step 5)."""

from __future__ import annotations

from typing import Any


def select_threshold_at_fpr(
    benign_scores: Any,
    *,
    target_fpr: float = 0.01,
) -> float:
    """Select frozen tau* on D_val benign scores at target FPR."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §3.2.")


def fit_platt_calibrator(
    val_logits: Any,
    val_labels: Any,
    *,
    diagnostic_folds: int = 5,
) -> dict[str, Any]:
    """Run 5-fold OOF diagnostic on D_val, then fit final (a, b) on 100% of D_val."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §3.2.")


def fit_late_fusion_stack(
    val_z_b2: Any,
    val_z_b1: Any,
    val_labels: Any,
    *,
    diagnostic_folds: int = 5,
) -> dict[str, Any]:
    """Fit C3_LateFusion_Stack w1*z_B2 + w2*z_B1 + b on D_val (5-fold OOF diag + full fit)."""
    raise NotImplementedError("Implement in Step 5 — see SQLi_Hybrid_Spec.md §4.3.")


__all__ = ["fit_late_fusion_stack", "fit_platt_calibrator", "select_threshold_at_fpr"]
