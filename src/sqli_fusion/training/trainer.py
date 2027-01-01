"""Resumable mixed-precision trainer with half-epoch PR-AUC early stopping (Step 3–4)."""

from __future__ import annotations

from typing import Any


def train_single_run(
    *,
    protocol: str,
    model_id: str,
    seed: int,
    cfg: Any,
    resume: bool = False,
) -> dict[str, Any]:
    """Train a single deterministic run_id and persist logits, gates, and status.json."""
    raise NotImplementedError("Implement in Step 3–4 — see SQLi_Hybrid_Spec.md §3.2 & §5.")


__all__ = ["train_single_run"]
