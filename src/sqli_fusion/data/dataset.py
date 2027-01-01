"""PyTorch Dataset and dynamic batch-padding collator (Step 3)."""

from __future__ import annotations

from typing import Any


class SQLiFusionDataset:
    """Dataset returning input_ids, attention_mask, lex_feats [30], label, and metadata."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §2.1 & §3.1.")


def dynamic_collate_fn(batch: list[dict[str, Any]], *, max_tokens: int = 192) -> dict[str, Any]:
    """Pad input_ids and attention_mask dynamically to min(max_tokens, batch_max_len)."""
    raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §2.1 Stage 4.")


__all__ = ["SQLiFusionDataset", "dynamic_collate_fn"]
