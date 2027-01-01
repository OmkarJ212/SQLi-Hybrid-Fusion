"""Shared PyTorch building blocks matching exact v3.1 tensor shapes."""

from __future__ import annotations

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
    """Masked attention pooling: ``[B, L, 768] -> [B, 768]`` (exact 98,560 trainable params).

    Architecture (``SQLi_Hybrid_Spec.md`` v3.1 §3.1):
    - ``Linear(768, 128)`` [98,432] -> ``Tanh``
    - ``Linear(128, 1, bias=False)`` [128]
    - AMP-safe float32 masked softmax over sequence dimension ``dim=1``
    - Weighted sum ``sum_t (a_t * H_t) -> [B, 768]``
    """

    def __init__(self, hidden_dim: int = 768, attn_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.proj = nn.Linear(self.hidden_dim, self.attn_dim)
        self.score = nn.Linear(self.attn_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(torch.tanh(self.proj(hidden_states)))  # [B, L, 1]
        scores_fp32 = scores.float()

        mask = attention_mask.unsqueeze(-1) if attention_mask.dim() == 2 else attention_mask
        valid = mask != 0
        masked_scores = scores_fp32.masked_fill(~valid, -1e9)
        attn_fp32 = torch.softmax(masked_scores, dim=1)
        attn_fp32 = torch.nan_to_num(attn_fp32, nan=0.0)

        has_valid = valid.any(dim=1, keepdim=True)
        attn_fp32 = torch.where(has_valid, attn_fp32, torch.zeros_like(attn_fp32))

        pooled_fp32 = torch.sum(attn_fp32 * hidden_states.float(), dim=1)
        return pooled_fp32.to(dtype=hidden_states.dtype)


class BertBottleneck(nn.Module):
    """BERT bottleneck projection: ``[B, 768] -> [B, 128]`` (exact 232,064 trainable params).

    Architecture (``SQLi_Hybrid_Spec.md`` v3.1 §3.1):
    - ``LayerNorm(768)`` [1,536] -> ``Dropout(0.20)``
    - ``Linear(768, 256)`` [196,864] -> ``GELU``
    - ``LayerNorm(256)`` [512] -> ``Dropout(0.20)``
    - ``Linear(256, 128)`` [32,896] -> ``LayerNorm(128)`` [256]

    Exact parameter count for defaults ``(768, 256, 128, 0.20)``:
    ``1,536 + 196,864 + 512 + 32,896 + 256 = 232,064``.
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 256,
        out_dim: int = 128,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.dropout_p = float(dropout)

        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StrictlyConvexGate(nn.Module):
    """Sample-adaptive strictly convex gate network: ``[B, 256] -> [B, 128]`` (exact 49,920 params).

    Architecture (``SQLi_Hybrid_Spec.md`` v3.1 §3.1):
    - ``gate_net``: ``Linear(256, 128)`` [32,896] -> ``LayerNorm(128)`` [256] -> ``GELU``
      -> ``Dropout(0.15)`` -> ``Linear(128, 128, bias_init=0)`` [16,512] -> ``Sigmoid``
    - ``fuse_norm``: ``LayerNorm(128)`` [256] applied to ``g_eff * h_bert + (1 - g_eff) * h_lex``

    Exact parameter count for defaults ``(128, 0.15)``:
    ``32,896 + 256 + 16,512 + 256 = 49,920``.
    """

    def __init__(self, dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.dim = int(dim)
        self.dropout_p = float(dropout)

        last_linear = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(last_linear.bias)

        self.gate_net = nn.Sequential(
            nn.Linear(2 * self.dim, self.dim),
            nn.LayerNorm(self.dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            last_linear,
        )
        self.fuse_norm = nn.LayerNorm(self.dim)

    def compute_gate(self, h_bert: torch.Tensor, h_lex: torch.Tensor) -> torch.Tensor:
        """Compute unmasked per-channel gate weights ``g_raw`` in ``(0, 1)`` (``[B, dim]``)."""
        z_cat = torch.cat([h_bert, h_lex], dim=-1)
        return torch.sigmoid(self.gate_net(z_cat))

    def fuse(
        self,
        h_bert: torch.Tensor,
        h_lex: torch.Tensor,
        g_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``LayerNorm(g_eff * h_bert + (1 - g_eff) * h_lex)`` (``[B, dim]``)."""
        return self.fuse_norm(g_eff * h_bert + (1.0 - g_eff) * h_lex)

    def forward(
        self,
        h_bert: torch.Tensor,
        h_lex: torch.Tensor,
        g_eff: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_raw = self.compute_gate(h_bert, h_lex)
        gate_used = g_raw if g_eff is None else g_eff
        return self.fuse(h_bert, h_lex, gate_used), g_raw


__all__ = [
    "BertBottleneck",
    "ElementwiseAffine",
    "LexicalResidualMLP",
    "MaskedAttentionPool",
    "StrictlyConvexGate",
]
