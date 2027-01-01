"""Model architectures parameterized from shared components to prevent drift."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sqli_fusion.models.components import (
    BertBottleneck,
    LexicalResidualMLP,
    MaskedAttentionPool,
    StrictlyConvexGate,
)


def _resolve_bert_backbone(backbone_name: str, bert_model: Any | None) -> nn.Module:
    """Return injected backbone or lazily load pretrained HuggingFace AutoModel."""
    if bert_model is not None:
        return bert_model
    from transformers import AutoModel

    return AutoModel.from_pretrained(backbone_name)


def _extract_last_hidden_state(outputs: Any) -> torch.Tensor:
    """Extract ``[B, L, H]`` token representations from HF or custom backbone outputs."""
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    if isinstance(outputs, dict) and "last_hidden_state" in outputs:
        return outputs["last_hidden_state"]
    raise TypeError(f"Unsupported backbone output type: {type(outputs).__name__}")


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

    def __init__(
        self,
        backbone_name: str = "bert-base-uncased",
        *,
        bert_model: Any = None,
        hidden_dim: int = 768,
        attn_dim: int = 128,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)

        self.bert = _resolve_bert_backbone(self.backbone_name, bert_model)
        self.pool = MaskedAttentionPool(hidden_dim=self.hidden_dim, attn_dim=self.attn_dim)
        self.head = nn.Linear(self.hidden_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lex_feats: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del lex_feats, kwargs
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = _extract_last_hidden_state(bert_out)
        pooled = self.pool(hidden, attention_mask)
        logits = self.head(pooled)
        return {"logits": logits}


class HybridSQLiNet(nn.Module):
    """Unified parameterized architecture for H1, A1, A2, A3, and H2.

    Exact new trainable parameter counts (excluding ``self.bert``):
    - ``H1_Symmetric_Concat`` (concat, no aux): ``401,213``
    - ``A1_GateOnly`` / ``A2_Gate_ModDrop`` (gate, no aux): ``426,429``
    - ``A3_Gate_ModDrop_Aux`` / ``H2_Gated_Hybrid`` (gate, with aux): ``426,687``
    """

    def __init__(
        self,
        fusion_mode: str = "gate",
        use_mod_drop: bool = True,
        use_aux_heads: bool = True,
        p_drop_bert: float = 0.20,
        p_drop_lex: float = 0.10,
        backbone_name: str = "bert-base-uncased",
        bert_model: Any = None,
        lex_dim: int = 30,
        hidden_dim: int = 768,
        attn_dim: int = 128,
        bottleneck_hidden: int = 256,
        d1: int = 128,
        d2: int = 128,
        bert_dropout: float = 0.20,
        lex_dropout: float = 0.15,
        gate_dropout: float = 0.15,
        head_dropout: float = 0.20,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        if fusion_mode not in ("concat", "gate"):
            raise ValueError(f"fusion_mode must be 'concat' or 'gate', got {fusion_mode!r}")
        if fusion_mode == "gate" and int(d1) != int(d2):
            raise ValueError(
                f"Strictly convex gate requires d1 == d2, got d1={d1!r}, d2={d2!r}"
            )
        if not (0.0 <= float(p_drop_bert) <= 1.0 and 0.0 <= float(p_drop_lex) <= 1.0):
            raise ValueError(
                f"p_drop_bert ({p_drop_bert}) and p_drop_lex ({p_drop_lex}) must be in [0, 1]"
            )
        if float(p_drop_bert) + float(p_drop_lex) > 1.0:
            raise ValueError(
                f"p_drop_bert + p_drop_lex must be <= 1.0, got {p_drop_bert + p_drop_lex}"
            )

        self.fusion_mode = str(fusion_mode)
        self.use_mod_drop = bool(use_mod_drop)
        self.use_aux_heads = bool(use_aux_heads)
        self.p_drop_bert = float(p_drop_bert)
        self.p_drop_lex = float(p_drop_lex)
        self.backbone_name = str(backbone_name)
        self.lex_dim = int(lex_dim)
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.bottleneck_hidden = int(bottleneck_hidden)
        self.d1 = int(d1)
        self.d2 = int(d2)
        self.head_hidden = int(head_hidden)

        self.bert = _resolve_bert_backbone(self.backbone_name, bert_model)
        self.pool = MaskedAttentionPool(hidden_dim=self.hidden_dim, attn_dim=self.attn_dim)
        self.bottleneck = BertBottleneck(
            in_dim=self.hidden_dim,
            hidden_dim=self.bottleneck_hidden,
            out_dim=self.d1,
            dropout=float(bert_dropout),
        )
        self.lex_mlp = LexicalResidualMLP(
            in_dim=self.lex_dim,
            hidden_dim=self.d2,
            dropout=float(lex_dropout),
        )

        if self.fusion_mode == "concat":
            self.gate: StrictlyConvexGate | None = None
            self.head = nn.Sequential(
                nn.Dropout(float(head_dropout)),
                nn.Linear(self.d1 + self.d2, self.d1),
                nn.GELU(),
                nn.Linear(self.d1, 1),
            )
        else:
            self.gate = StrictlyConvexGate(dim=self.d1, dropout=float(gate_dropout))
            self.head = nn.Sequential(
                nn.Dropout(float(head_dropout)),
                nn.Linear(self.d1, self.head_hidden),
                nn.GELU(),
                nn.Linear(self.head_hidden, 1),
            )

        if self.use_aux_heads:
            self.aux_bert: nn.Linear | None = nn.Linear(self.d1, 1)
            self.aux_lex: nn.Linear | None = nn.Linear(self.d2, 1)
        else:
            self.aux_bert = None
            self.aux_lex = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lex_feats: torch.Tensor,
        *,
        force_mod_draw: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = _extract_last_hidden_state(bert_out)
        e_bert = self.pool(hidden, attention_mask)
        h_bert = self.bottleneck(e_bert)
        h_lex = self.lex_mlp(lex_feats)

        # Auxiliary heads are tapped STRICTLY BEFORE modality dropout.
        z_bert = self.aux_bert(h_bert) if self.aux_bert is not None else None
        z_lex = self.aux_lex(h_lex) if self.aux_lex is not None else None

        if self.fusion_mode == "concat":
            z_fused = self.head(torch.cat([h_bert, h_lex], dim=-1))
            return {
                "logits": z_fused,
                "z_bert": z_bert,
                "z_lex": z_lex,
                "g_raw": None,
                "g_eff": None,
                "active_mask": None,
                "gate_mean": None,
            }

        assert self.gate is not None
        g_raw = self.gate.compute_gate(h_bert, h_lex)
        batch_size = h_bert.shape[0]

        if (self.training and self.use_mod_drop) or (force_mod_draw is not None):
            if force_mod_draw is not None:
                u = force_mod_draw.to(device=h_bert.device)
                if u.shape != (batch_size,):
                    raise ValueError(
                        f"force_mod_draw must have shape ({batch_size},), got {tuple(u.shape)}"
                    )
            else:
                u = torch.rand(batch_size, device=h_bert.device)

            drop_bert = u < self.p_drop_bert
            drop_lex = (u >= self.p_drop_bert) & (u < self.p_drop_bert + self.p_drop_lex)
            active_mask = ~(drop_bert | drop_lex)

            g_eff = torch.where(
                drop_bert.unsqueeze(-1),
                torch.zeros_like(g_raw),
                torch.where(
                    drop_lex.unsqueeze(-1),
                    torch.ones_like(g_raw),
                    g_raw,
                ),
            )
        else:
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=h_bert.device)
            g_eff = g_raw

        h_fused = self.gate.fuse(h_bert, h_lex, g_eff)
        z_fused = self.head(h_fused)

        return {
            "logits": z_fused,
            "z_bert": z_bert,
            "z_lex": z_lex,
            "g_raw": g_raw,
            "g_eff": g_eff,
            "active_mask": active_mask,
            "gate_mean": g_raw.mean(dim=-1),
        }


__all__ = ["BertClassifierNet", "HybridSQLiNet", "LexicalOnlyNet"]
