"""Unified BCEWithLogitsLoss(pos_weight=2.0) and per-channel gate regularizer (Step 3)."""

from __future__ import annotations

from typing import Any


def per_channel_gate_regularizer(g_raw: Any, active_mask: Any) -> Any:
    """Compute (1/128) * sum_j (mean_{i in S_both} g_{raw,i,j} - 0.5)^2."""
    raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.2.")


def compute_hybrid_loss(
    outputs: dict[str, Any],
    labels: Any,
    *,
    pos_weight: float = 2.0,
    lambda_bert: float = 0.0,
    lambda_lex: float = 0.0,
    lambda_gate: float = 0.0,
) -> dict[str, Any]:
    """Unified BCE primary loss plus optional pre-dropout aux and per-channel gate losses."""
    raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.2.")


__all__ = ["compute_hybrid_loss", "per_channel_gate_regularizer"]
