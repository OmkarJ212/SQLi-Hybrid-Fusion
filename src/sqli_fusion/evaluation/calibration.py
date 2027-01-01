"""Threshold selection (1.0% Val FPR), Platt scaling, and late-fusion stack (Step 5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def _to_finite_1d_float64(values: Any, name: str) -> np.ndarray:
    """Convert input to a non-empty 1D finite float64 array."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _to_binary_1d_int(labels: Any, name: str) -> np.ndarray:
    """Convert input to a non-empty 1D binary {0, 1} integer array."""
    arr = np.asarray(labels, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    unique = set(np.unique(arr).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(f"{name} must contain only binary {{0, 1}} values, got {sorted(unique)}.")
    return arr


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid in float64."""
    x_clipped = np.clip(np.asarray(x, dtype=np.float64), -500.0, 500.0)
    out = np.empty_like(x_clipped, dtype=np.float64)
    pos = x_clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x_clipped[pos]))
    exp_neg = np.exp(x_clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def select_threshold_at_fpr(
    benign_scores: Any,
    *,
    target_fpr: float = 0.01,
) -> float:
    """Select frozen tau* on D_val benign scores guaranteeing empirical FPR <= target_fpr.

    Predictions use the strict inequality ``score > tau*`` across both
    ``calibration.py`` and ``metrics.py``. With ``k = max(1, floor(target_fpr * N))``
    and ``tau* = sorted_desc[k - 1]``, at most ``k - 1`` benign scores exceed
    ``tau*`` (or ``0`` when ``floor(target_fpr * N) == 0``), ensuring
    ``np.mean(benign_scores > tau*) <= target_fpr`` even under arbitrary ties.
    """
    scores = _to_finite_1d_float64(benign_scores, "benign_scores")
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must satisfy 0 < target_fpr < 1, got {target_fpr!r}.")

    sorted_desc = np.sort(scores)[::-1]
    k = max(1, int(math.floor(target_fpr * len(sorted_desc))))
    return float(sorted_desc[k - 1])


def apply_platt(logits: Any, a: float, b: float) -> np.ndarray:
    """Apply frozen Platt parameters ``sigmoid(a * logits + b)`` in float64."""
    z = np.asarray(logits, dtype=np.float64)
    return _sigmoid(float(a) * z + float(b))


def compute_ece_brier(
    probs: Any,
    labels: Any,
    *,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute equal-width Expected Calibration Error (ECE) and Brier score."""
    p = np.clip(_to_finite_1d_float64(probs, "probs"), 0.0, 1.0)
    y = _to_binary_1d_int(labels, "labels").astype(np.float64)
    if p.size != y.size:
        raise ValueError(f"probs length ({p.size}) != labels length ({y.size}).")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}.")

    brier = float(np.mean((p - y) ** 2))
    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    n_total = float(p.size)
    for i in range(int(n_bins)):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (p >= low) & (p <= high) if i == 0 else (p > low) & (p <= high)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(p[mask]))
            mean_acc = float(np.mean(y[mask]))
            ece += (count / n_total) * abs(mean_conf - mean_acc)

    return {"ece": float(ece), "brier": brier}


def fit_platt_calibrator(
    val_logits: Any,
    val_labels: Any,
    *,
    diagnostic_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run stratified OOF diagnostic on D_val, then fit final (a, b) on 100% of D_val."""
    z = _to_finite_1d_float64(val_logits, "val_logits")
    y = _to_binary_1d_int(val_labels, "val_labels")
    if z.size != y.size:
        raise ValueError(f"val_logits length ({z.size}) != val_labels length ({y.size}).")
    if len(np.unique(y)) < 2:
        raise ValueError("val_labels must contain both classes (0 and 1) to fit Platt scaling.")

    min_class_count = int(np.bincount(y, minlength=2).min())
    n_splits = min(int(diagnostic_folds), min_class_count)

    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        oof_probs = np.empty(z.size, dtype=np.float64)
        for tr_idx, va_idx in skf.split(z, y):
            lr_fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr_fold.fit(z[tr_idx].reshape(-1, 1), y[tr_idx])
            oof_probs[va_idx] = apply_platt(
                z[va_idx], float(lr_fold.coef_[0, 0]), float(lr_fold.intercept_[0])
            )
        diag = compute_ece_brier(oof_probs, y, n_bins=15)
        oof_ece = diag["ece"]
        oof_brier = diag["brier"]
    else:
        n_splits = 0
        oof_ece = float("nan")
        oof_brier = float("nan")

    lr_full = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr_full.fit(z.reshape(-1, 1), y)

    return {
        "a": float(lr_full.coef_[0, 0]),
        "b": float(lr_full.intercept_[0]),
        "oof_ece": oof_ece,
        "oof_brier": oof_brier,
        "n_val": int(y.size),
        "diagnostic_folds": int(n_splits),
    }


def fit_late_fusion_stack(
    val_z_b2: Any,
    val_z_b1: Any,
    val_labels: Any,
    *,
    diagnostic_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit C3_LateFusion_Stack w1*z_B2 + w2*z_B1 + b on D_val (OOF diag + full fit)."""
    z_b2 = _to_finite_1d_float64(val_z_b2, "val_z_b2")
    z_b1 = _to_finite_1d_float64(val_z_b1, "val_z_b1")
    y = _to_binary_1d_int(val_labels, "val_labels")
    if not (z_b2.size == z_b1.size == y.size):
        raise ValueError(
            f"Input lengths must match: val_z_b2={z_b2.size}, val_z_b1={z_b1.size}, "
            f"val_labels={y.size}."
        )
    if len(np.unique(y)) < 2:
        raise ValueError("val_labels must contain both classes (0 and 1) to fit late fusion.")

    X = np.column_stack([z_b2, z_b1])
    min_class_count = int(np.bincount(y, minlength=2).min())
    n_splits = min(int(diagnostic_folds), min_class_count)

    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        oof_logits = np.empty(y.size, dtype=np.float64)
        for tr_idx, va_idx in skf.split(X, y):
            lr_fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr_fold.fit(X[tr_idx], y[tr_idx])
            oof_logits[va_idx] = lr_fold.decision_function(X[va_idx])
        oof_pr_auc = float(average_precision_score(y, oof_logits))
        oof_roc_auc = float(roc_auc_score(y, oof_logits))
        oof_tau = select_threshold_at_fpr(oof_logits[y == 0], target_fpr=0.01)
        oof_fpr_at_tau = float(np.mean(oof_logits[y == 0] > oof_tau))
        oof_tpr_at_tau = float(np.mean(oof_logits[y == 1] > oof_tau))
        cal_diag = compute_ece_brier(_sigmoid(oof_logits), y, n_bins=15)
        oof_ece = cal_diag["ece"]
        oof_brier = cal_diag["brier"]
    else:
        n_splits = 0
        oof_pr_auc = float("nan")
        oof_roc_auc = float("nan")
        oof_fpr_at_tau = float("nan")
        oof_tpr_at_tau = float("nan")
        oof_ece = float("nan")
        oof_brier = float("nan")

    lr_full = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr_full.fit(X, y)

    return {
        "w1": float(lr_full.coef_[0, 0]),
        "w2": float(lr_full.coef_[0, 1]),
        "b": float(lr_full.intercept_[0]),
        "oof_pr_auc": oof_pr_auc,
        "oof_roc_auc": oof_roc_auc,
        "oof_fpr_at_tau": oof_fpr_at_tau,
        "oof_tpr_at_tau": oof_tpr_at_tau,
        "oof_ece": oof_ece,
        "oof_brier": oof_brier,
        "n_val": int(y.size),
        "diagnostic_folds": int(n_splits),
    }


__all__ = [
    "apply_platt",
    "compute_ece_brier",
    "fit_late_fusion_stack",
    "fit_platt_calibrator",
    "select_threshold_at_fpr",
]
