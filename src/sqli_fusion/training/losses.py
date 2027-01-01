"""Unified BCEWithLogitsLoss(pos_weight=2.0) and per-channel gate regularizer (Step 3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


def per_channel_gate_regularizer(
    g_raw: torch.Tensor,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``(1 / D) * sum_j (mean_{i in S_both} g_{raw, i, j} - 0.5)^2``.

    Only samples where both modalities are active (``active_mask == True``) contribute.
    When ``|S_both| == 0`` (or ``g_raw`` is empty), returns a graph-connected zero tensor
    with zero NaNs.
    """
    if g_raw.numel() == 0:
        return g_raw.sum() * 0.0

    if active_mask is None:
        active = torch.ones(g_raw.shape[0], device=g_raw.device, dtype=torch.bool)
    else:
        active = active_mask.reshape(-1).to(device=g_raw.device, dtype=torch.bool)

    if int(active.sum().item()) == 0:
        return g_raw.float().sum() * 0.0

    s_both = g_raw[active].float()
    channel_means = s_both.mean(dim=0)
    return ((channel_means - 0.5) ** 2).mean()


def compute_hybrid_loss(
    outputs: Mapping[str, Any] | torch.Tensor,
    labels: torch.Tensor,
    *,
    pos_weight: float = 2.0,
    lambda_bert: float = 0.0,
    lambda_lex: float = 0.0,
    lambda_gate: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute unified BCE primary loss plus optional pre-dropout aux and gate losses.

    Parameters
    ----------
    outputs:
        Model forward dictionary containing ``"logits"`` (or a bare logit tensor),
        plus optional ``"z_bert"``, ``"z_lex"``, ``"g_raw"``, and ``"active_mask"``.
    labels:
        Binary ground-truth labels of shape ``[B]`` or ``[B, 1]``.
    pos_weight:
        Positive-class weight for ``BCEWithLogitsLoss`` (Spec v3.1 §3.2: ``2.0``).
    lambda_bert:
        Weight for auxiliary pre-dropout BERT head BCE loss.
    lambda_lex:
        Weight for auxiliary pre-dropout lexical head BCE loss.
    lambda_gate:
        Weight for per-channel gate anti-collapse regularizer.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with keys ``"loss"``, ``"primary"``, ``"aux_bert"``, ``"aux_lex"``,
        and ``"gate_reg"``.
    """
    out_map: Mapping[str, Any] = (
        {"logits": outputs} if isinstance(outputs, torch.Tensor) else outputs
    )
    logits = (out_map["logits"] if "logits" in out_map else out_map["z_fused"]).float()
    y = labels.to(device=logits.device, dtype=torch.float32).reshape(-1)
    pw = torch.tensor([float(pos_weight)], device=logits.device, dtype=torch.float32)

    primary = F.binary_cross_entropy_with_logits(logits.reshape(-1), y, pos_weight=pw)
    zero = logits.sum() * 0.0

    aux_bert = zero
    lam_bert = float(lambda_bert)
    z_bert = out_map.get("z_bert")
    if lam_bert > 0.0 and z_bert is not None:
        z_bert_f32 = z_bert.float()
        pw_b = torch.tensor([float(pos_weight)], device=z_bert_f32.device, dtype=torch.float32)
        y_b = labels.to(device=z_bert_f32.device, dtype=torch.float32).reshape(-1)
        aux_bert = F.binary_cross_entropy_with_logits(z_bert_f32.reshape(-1), y_b, pos_weight=pw_b)

    aux_lex = zero
    lam_lex = float(lambda_lex)
    z_lex = out_map.get("z_lex")
    if lam_lex > 0.0 and z_lex is not None:
        z_lex_f32 = z_lex.float()
        pw_l = torch.tensor([float(pos_weight)], device=z_lex_f32.device, dtype=torch.float32)
        y_l = labels.to(device=z_lex_f32.device, dtype=torch.float32).reshape(-1)
        aux_lex = F.binary_cross_entropy_with_logits(z_lex_f32.reshape(-1), y_l, pos_weight=pw_l)

    gate_reg = zero
    lam_gate = float(lambda_gate)
    g_raw = out_map.get("g_raw")
    if lam_gate > 0.0 and g_raw is not None:
        gate_reg = per_channel_gate_regularizer(g_raw, out_map.get("active_mask"))

    total = primary + lam_bert * aux_bert + lam_lex * aux_lex + lam_gate * gate_reg
    return {
        "loss": total,
        "primary": primary,
        "aux_bert": aux_bert,
        "aux_lex": aux_lex,
        "gate_reg": gate_reg,
    }


__all__ = ["compute_hybrid_loss", "per_channel_gate_regularizer"]
