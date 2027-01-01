"""Shared PyTorch building blocks matching exact v3.1 tensor shapes (Step 3)."""

from __future__ import annotations

from typing import Any


class ElementwiseAffine:
    """Learnable per-feature affine transform w * x + b (no cross-feature LayerNorm)."""

    def __init__(self, dim: int = 30) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §2.3 & §3.1.")


class MaskedAttentionPool:
    """Masked attention pooling: [B, L, 768] -> [B, 768] (98,560 trainable params)."""

    def __init__(self, hidden_dim: int = 768, attn_dim: int = 128) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1.")


class LexicalResidualMLP:
    """Lexical residual MLP branch: [B, 30] -> [B, 128] (37,564 trainable params)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1.")


class StrictlyConvexGate:
    """Sample-adaptive strictly convex gate network: [B, 256] -> [B, 128] (49,920 params)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1.")


__all__ = [
    "ElementwiseAffine",
    "LexicalResidualMLP",
    "MaskedAttentionPool",
    "StrictlyConvexGate",
]
