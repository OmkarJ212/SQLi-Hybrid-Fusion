"""Shared PyTorch building blocks matching exact v3.1 tensor shapes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ElementwiseAffine(nn.Module):
    """Learnable per-feature affine transform ``w * x + b`` (no cross-feature LayerNorm).

    Trainable parameter count: ``2 * dim`` (``60`` for default ``dim=30``).
    Initialized to identity (``weight = 1``, ``bias = 0``).
    """

    def __init__(self, dim: int = 30) -> None:
        super().__init__()
        if int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim!r}")
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias


class LexicalResidualMLP(nn.Module):
    """Lexical residual MLP branch: ``[B, 30] -> [B, 128]`` (exact 37,564 trainable params).

    Architecture (``SQLi_Hybrid_Spec.md`` v3.1 §3.1):
    - ``ElementwiseAffine(30)`` [60]
    - ``Linear(30, 128)`` [3,968] -> ``GELU`` -> ``LayerNorm(128)`` [256]
      -> ``Dropout(0.15)`` -> ``u1``
    - Residual block: ``Linear(128, 128)`` [16,512] -> ``GELU`` -> ``Dropout(0.15)``
      -> ``Linear(128, 128)`` [16,512] -> ``Add(u1)`` -> ``LayerNorm(128)`` [256] -> ``h_lex``

    Exact parameter count for defaults ``(30, 128, 0.15)``:
    ``60 + 3,968 + 256 + 16,512 + 16,512 + 256 = 37,564``.
    """

    def __init__(
        self,
        in_dim: int = 30,
        hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        self.input_affine = ElementwiseAffine(self.in_dim)
        self.in_proj = nn.Linear(self.in_dim, self.hidden_dim)
        self.in_act = nn.GELU()
        self.in_norm = nn.LayerNorm(self.hidden_dim)
        self.in_drop = nn.Dropout(self.dropout_p)

        self.res_fc1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.res_act = nn.GELU()
        self.res_drop = nn.Dropout(self.dropout_p)
        self.res_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_aff = self.input_affine(x)
        u1 = self.in_drop(self.in_norm(self.in_act(self.in_proj(x_aff))))
        res = self.res_fc2(self.res_drop(self.res_act(self.res_fc1(u1))))
        return self.out_norm(u1 + res)


class MaskedAttentionPool(nn.Module):
    """Masked attention pooling: ``[B, L, 768] -> [B, 768]`` (98,560 trainable params)."""

    def __init__(self, hidden_dim: int = 768, attn_dim: int = 128) -> None:
        super().__init__()
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1.")


class StrictlyConvexGate(nn.Module):
    """Sample-adaptive strictly convex gate network: ``[B, 256] -> [B, 128]`` (49,920 params)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1.")


__all__ = [
    "ElementwiseAffine",
    "LexicalResidualMLP",
    "MaskedAttentionPool",
    "StrictlyConvexGate",
]
