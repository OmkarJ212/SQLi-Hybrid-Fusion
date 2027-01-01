"""Differential layer-wise AdamW parameter groups and cosine warmup schedule (Step 3)."""

from __future__ import annotations

from typing import Any


def build_optimizer_and_scheduler(
    model: Any,
    cfg: Any,
    *,
    total_steps: int,
) -> tuple[Any, Any]:
    """Build AdamW with layer-wise LR decay (0.95) and 10% linear warmup + cosine decay."""
    raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.2.")


__all__ = ["build_optimizer_and_scheduler"]
