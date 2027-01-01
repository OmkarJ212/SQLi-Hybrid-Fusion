"""Differential layer-wise AdamW parameter groups and cosine warmup schedule (Step 3)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from sqli_fusion.models.components import ElementwiseAffine

_BERT_LAYER_RE = re.compile(r"(?:^|\.)bert\.encoder\.layer\.(\d+)\.")

_DEFAULT_TRANSFORMER_HP: dict[str, Any] = {
    "lr_bert_top": 2.0e-5,
    "layer_lr_decay": 0.95,
    "lr_embeddings": 1.0e-5,
    "lr_head": 3.0e-4,
    "warmup_ratio": 0.10,
    "min_lr": 1.0e-6,
    "weight_decay": 0.01,
    "betas": (0.9, 0.999),
    "adam_eps": 1.0e-8,
}


def _extract_transformer_cfg(cfg: Any | None) -> dict[str, Any]:
    """Pull transformer optimizer hyperparameters from ProjectConfig or mapping."""
    resolved = dict(_DEFAULT_TRANSFORMER_HP)
    if cfg is None:
        return resolved

    training = getattr(cfg, "training", None)
    section: Mapping[str, Any] | None = None
    if isinstance(training, Mapping):
        candidate = training.get("transformer")
        if isinstance(candidate, Mapping):
            section = candidate
    elif isinstance(cfg, Mapping):
        if isinstance(cfg.get("training"), Mapping) and isinstance(
            cfg["training"].get("transformer"), Mapping
        ):
            section = cfg["training"]["transformer"]
        elif isinstance(cfg.get("transformer"), Mapping):
            section = cfg["transformer"]
        else:
            section = cfg

    if section is not None:
        for key in _DEFAULT_TRANSFORMER_HP:
            if key in section and section[key] is not None:
                resolved[key] = section[key]

    betas_raw = resolved["betas"]
    resolved["betas"] = (float(betas_raw[0]), float(betas_raw[1]))
    for float_key in (
        "lr_bert_top",
        "layer_lr_decay",
        "lr_embeddings",
        "lr_head",
        "warmup_ratio",
        "min_lr",
        "weight_decay",
        "adam_eps",
    ):
        resolved[float_key] = float(resolved[float_key])
    return resolved


def _detect_num_bert_layers(model: nn.Module) -> int:
    """Detect BERT encoder layer count dynamically (12 for bert-base, 2 for tiny test BERT)."""
    bert = getattr(model, "bert", None)
    if bert is not None:
        bert_cfg = getattr(bert, "config", None)
        num_layers = getattr(bert_cfg, "num_hidden_layers", None)
        if isinstance(num_layers, int) and num_layers > 0:
            return num_layers
        encoder = getattr(bert, "encoder", None)
        layers = getattr(encoder, "layer", None)
        if layers is not None and len(layers) > 0:
            return int(len(layers))

    max_layer_idx = -1
    for name, _ in model.named_parameters():
        match = _BERT_LAYER_RE.search(name)
        if match is not None:
            max_layer_idx = max(max_layer_idx, int(match.group(1)))
    if max_layer_idx >= 0:
        return max_layer_idx + 1
    return 12


def _collect_no_decay_param_ids(model: nn.Module) -> set[int]:
    """Collect parameter IDs owned directly by LayerNorm or ElementwiseAffine modules."""
    no_decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, ElementwiseAffine)):
            for param in module.parameters(recurse=False):
                no_decay_ids.add(id(param))
    return no_decay_ids


def _is_no_decay_param(name: str, param: torch.Tensor, no_decay_ids: set[int]) -> bool:
    """Return True if parameter must receive weight_decay=0.0 per Spec v3.1 §3.2."""
    if param.ndim < 2 or id(param) in no_decay_ids:
        return True
    lower_parts = name.lower().split(".")
    if lower_parts[-1] == "bias":
        return True
    return any(
        token in part
        for part in lower_parts
        for token in ("norm", "affine", "bias")
    )


def _classify_param_lr(
    name: str,
    *,
    num_layers: int,
    lr_bert_top: float,
    layer_lr_decay: float,
    lr_embeddings: float,
    lr_head: float,
) -> tuple[str, float]:
    """Assign (bucket_name, learning_rate) for a named model parameter."""
    clean_name = name[7:] if name.startswith("module.") else name

    if clean_name.startswith("bert.embeddings.") or ".bert.embeddings." in clean_name:
        return "bert.embeddings", lr_embeddings

    match = _BERT_LAYER_RE.search(clean_name)
    if match is not None:
        layer_idx = int(match.group(1))
        exponent = max(0, num_layers - 1 - layer_idx)
        lr = lr_bert_top * (layer_lr_decay**exponent)
        return f"bert.encoder.layer.{layer_idx:02d}", lr

    if clean_name.startswith("bert.pooler.") or ".bert.pooler." in clean_name:
        return "bert.pooler", lr_bert_top

    if clean_name.startswith("bert."):
        return "bert.other", lr_bert_top

    return "head", lr_head


def _make_cosine_warmup_lambda(
    *,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float,
) -> Callable[[int], float]:
    """Build per-group linear-warmup + cosine-decay multiplier function for LambdaLR."""

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return _lr_lambda


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: Any | None,
    *,
    total_steps: int,
) -> tuple[AdamW, LambdaLR]:
    """Build AdamW with layer-wise LR decay (0.95) and 10% linear warmup + cosine decay.

    Parameter LR assignment (Spec v3.1 §3.2):
    - ``bert.embeddings.*`` -> ``lr_embeddings`` (``1e-5``)
    - ``bert.encoder.layer.{l}.*`` -> ``lr_bert_top * (layer_lr_decay ** (L - 1 - l))``
    - ``bert.pooler.*`` -> ``lr_bert_top`` (``2e-5``)
    - All non-BERT parameters -> ``lr_head`` (``3e-4``)

    Weight decay is ``0.0`` for biases, 1D parameters, ``LayerNorm``, and
    ``ElementwiseAffine``, and ``0.01`` for all other 2D+ weights.
    """
    if int(total_steps) <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps!r}")

    hp = _extract_transformer_cfg(cfg)
    num_layers = _detect_num_bert_layers(model)
    no_decay_ids = _collect_no_decay_param_ids(model)

    grouped: dict[tuple[str, bool], dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        bucket, lr = _classify_param_lr(
            name,
            num_layers=num_layers,
            lr_bert_top=hp["lr_bert_top"],
            layer_lr_decay=hp["layer_lr_decay"],
            lr_embeddings=hp["lr_embeddings"],
            lr_head=hp["lr_head"],
        )
        no_decay = _is_no_decay_param(name, param, no_decay_ids)
        wd = 0.0 if no_decay else hp["weight_decay"]
        key = (bucket, no_decay)
        if key not in grouped:
            suffix = "no_decay" if no_decay else "decay"
            grouped[key] = {
                "name": f"{bucket}.{suffix}",
                "params": [],
                "lr": lr,
                "weight_decay": wd,
            }
        grouped[key]["params"].append(param)

    param_groups = list(grouped.values())
    if not param_groups:
        raise ValueError("Model has no trainable parameters (requires_grad=True).")

    optimizer = AdamW(
        param_groups,
        betas=hp["betas"],
        eps=hp["adam_eps"],
    )

    steps_int = int(total_steps)
    warmup_ratio = hp["warmup_ratio"]
    warmup_steps = (
        max(1, int(round(warmup_ratio * steps_int)))
        if (steps_int > 1 and warmup_ratio > 0.0)
        else 0
    )

    min_lr = hp["min_lr"]
    lr_lambdas = [
        _make_cosine_warmup_lambda(
            warmup_steps=warmup_steps,
            total_steps=steps_int,
            min_ratio=min(1.0, min_lr / float(group["lr"])) if float(group["lr"]) > 0.0 else 1.0,
        )
        for group in param_groups
    ]
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambdas)
    return optimizer, scheduler


__all__ = ["build_optimizer_and_scheduler"]
