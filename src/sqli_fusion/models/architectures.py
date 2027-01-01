"""Model architectures parameterized from shared components to prevent drift."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sqli_fusion.models.components import LexicalResidualMLP


class LexicalOnlyNet(nn.Module):
    """``B1_Lexical_Only``: ``[30 -> 128 -> 128 -> 64 -> 1]`` (exact 45,885 trainable params).

    Architecture (``SQLi_Hybrid_Spec.md`` v3.1 §3.1 & §4.2):
    - ``LexicalResidualMLP(in_dim=30, hidden_dim=128, dropout=0.15)`` [37,564 params]
    - ``Dropout(0.20) -> Linear(128, 64) [8,256] -> GELU -> Linear(64, 1) [65]``

    Verified exact trainable parameter count for default arguments:
    ``37,564 + 8,256 + 65 = 45,885``.
    """

    def __init__(
        self,
        in_dim: int = 30,
        hidden_dim: int = 128,
        head_hidden: int = 64,
        lex_dropout: float = 0.15,
        head_dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.head_hidden = int(head_hidden)

        self.lexical_branch = LexicalResidualMLP(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            dropout=float(lex_dropout),
        )
        self.head = nn.Sequential(
            nn.Dropout(float(head_dropout)),
            nn.Linear(self.hidden_dim, self.head_hidden),
            nn.GELU(),
            nn.Linear(self.head_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw ``[B, 1]`` classification logits from scaled ``[B, 30]`` lexical features."""
        h_lex = self.lexical_branch(x)
        return self.head(h_lex)


class BertClassifierNet(nn.Module):
    """``B2_BERT_Retrained`` / ``C4_BERT_Raw``: BERT + Pool + Linear(768, 1) (99,329 new)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1 & §4.2.")


class HybridSQLiNet(nn.Module):
    """Unified parameterized architecture for H1, A1, A2, A3, and H2 (401,213 / 426,687 new)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1 & §4.2–4.3.")


__all__ = ["BertClassifierNet", "HybridSQLiNet", "LexicalOnlyNet"]
