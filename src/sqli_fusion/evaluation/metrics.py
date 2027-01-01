"""Matched-FPR, transferred tau*, hard-negative FPR, and per-tamper metrics (Step 5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from sqli_fusion.evaluation.calibration import (
    apply_platt,
    compute_ece_brier,
    select_threshold_at_fpr,
)

_REQUIRED_TAMPER_COLS = ("label", "logit", "tamper_method", "tamper_family", "attack_technique")


def _format_fpr_key(prefix: str, target: float) -> str:
    """Format FPR target key (e.g. 0.005 -> 'recall_at_fpr_005', 0.01 -> 'recall_at_fpr_010')."""
    return f"{prefix}_{int(round(target * 1000)):03d}"


def _recall_at_max_fpr(y: np.ndarray, z: np.ndarray, target_fpr: float) -> float:
    """Return maximum TPR where empirical FPR <= target_fpr along the ROC curve."""
    fpr, tpr, _ = roc_curve(y, z, drop_intermediate=False)
    valid = fpr <= target_fpr
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def compute_slice_metrics(
    logits: Any,
    labels: Any,
    *,
    tau_star: float,
    matched_fpr_targets: Sequence[float] = (0.005, 0.01),
    platt_params: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, Recall@FPR, TPR@tau*, FPR@tau*, Precision@tau*, and F1@tau*.

    Single-class slices return ``nan`` for ranking metrics (``pr_auc``, ``roc_auc``,
    and ``recall_at_fpr_*``) rather than raising. Thresholded predictions use the
    strict inequality ``logits > tau_star`` matching ``select_threshold_at_fpr``.
    """
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if z.size == 0:
        raise ValueError("logits and labels must be non-empty.")
    if z.size != y.size:
        raise ValueError(f"logits length ({z.size}) != labels length ({y.size}).")

    n_total = int(y.size)
    n_benign = int(np.sum(y == 0))
    n_malicious = int(np.sum(y == 1))

    pred = (z > float(tau_star)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    tpr_at_tau = float(tp / n_malicious) if n_malicious > 0 else float("nan")
    fpr_at_tau = float(fp / n_benign) if n_benign > 0 else float("nan")
    precision_at_tau = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1_at_tau = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    metrics: dict[str, float] = {}
    both_classes = n_benign > 0 and n_malicious > 0
    if both_classes:
        metrics["pr_auc"] = float(average_precision_score(y, z))
        metrics["roc_auc"] = float(roc_auc_score(y, z))
        for target in matched_fpr_targets:
            metrics[_format_fpr_key("recall_at_fpr", float(target))] = _recall_at_max_fpr(
                y, z, float(target)
            )
    else:
        metrics["pr_auc"] = float("nan")
        metrics["roc_auc"] = float("nan")
        for target in matched_fpr_targets:
            metrics[_format_fpr_key("recall_at_fpr", float(target))] = float("nan")

    metrics["tpr_at_tau"] = tpr_at_tau
    metrics["fpr_at_tau"] = fpr_at_tau
    metrics["f1_at_tau"] = f1_at_tau
    metrics["precision_at_tau"] = precision_at_tau
    metrics["n_total"] = float(n_total)
    metrics["n_benign"] = float(n_benign)
    metrics["n_malicious"] = float(n_malicious)

    if platt_params is not None:
        probs = apply_platt(z, float(platt_params["a"]), float(platt_params["b"]))
        cal = compute_ece_brier(probs, y, n_bins=15)
        metrics["ece"] = cal["ece"]
        metrics["brier"] = cal["brier"]

    return metrics


def compute_hard_neg_metrics(
    logits: Any,
    strata: Any,
    *,
    tau_star: float,
) -> dict[str, float]:
    """Compute overall and per-stratum false positive rate at frozen ``tau_star``."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    s = np.asarray(strata).reshape(-1)
    if z.size == 0:
        raise ValueError("logits and strata must be non-empty.")
    if z.size != s.size:
        raise ValueError(f"logits length ({z.size}) != strata length ({s.size}).")

    fp_mask = z > float(tau_star)
    result: dict[str, float] = {
        "overall_fpr": float(np.mean(fp_mask)),
        "n_total": float(z.size),
        "n_fp": float(np.sum(fp_mask)),
    }

    unique_strata = sorted({str(val) for val in s.tolist()})
    str_s = np.asarray([str(val) for val in s.tolist()], dtype=object)
    for stratum in unique_strata:
        mask = str_s == stratum
        result[f"fpr_{stratum}"] = float(np.mean(fp_mask[mask]))
        result[f"n_{stratum}"] = float(np.sum(mask))

    return result


def compute_per_tamper_breakdown(
    df_preds: pd.DataFrame,
    *,
    tau_star: float | None = None,
    fpr_target: float = 0.01,
) -> pd.DataFrame:
    """Break down recall at ``tau_star`` and matched FPR across tamper groups.

    Groups attack rows (``label == 1``) by ``tamper_method``, ``tamper_family``,
    and ``attack_technique``. Matched FPR threshold is derived strictly from the
    benign rows (``label == 0``) present in ``df_preds``.
    """
    missing = [col for col in _REQUIRED_TAMPER_COLS if col not in df_preds.columns]
    if missing:
        raise ValueError(f"df_preds is missing required columns: {missing}.")

    fpr_col = _format_fpr_key("recall_at_fpr", float(fpr_target))
    benign_scores = df_preds.loc[df_preds["label"] == 0, "logit"].to_numpy(dtype=np.float64)
    tau_fpr = (
        select_threshold_at_fpr(benign_scores, target_fpr=float(fpr_target))
        if benign_scores.size > 0
        else None
    )

    attacks = df_preds.loc[df_preds["label"] == 1]
    rows: list[dict[str, Any]] = []
    for group_type in ("tamper_method", "tamper_family", "attack_technique"):
        if attacks.empty:
            continue
        for group_value, subset in attacks.groupby(group_type, sort=True, dropna=True):
            sub_logits = subset["logit"].to_numpy(dtype=np.float64)
            recall_at_tau = (
                float(np.mean(sub_logits > float(tau_star)))
                if tau_star is not None
                else float("nan")
            )
            recall_at_fpr = (
                float(np.mean(sub_logits > tau_fpr)) if tau_fpr is not None else float("nan")
            )
            rows.append(
                {
                    "group_type": group_type,
                    "group_value": str(group_value),
                    "n_attacks": int(sub_logits.size),
                    "recall_at_tau": recall_at_tau,
                    fpr_col: recall_at_fpr,
                }
            )

    return pd.DataFrame(
        rows,
        columns=["group_type", "group_value", "n_attacks", "recall_at_tau", fpr_col],
    )


__all__ = [
    "compute_hard_neg_metrics",
    "compute_per_tamper_breakdown",
    "compute_slice_metrics",
]
