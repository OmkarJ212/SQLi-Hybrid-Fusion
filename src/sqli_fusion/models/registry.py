"""Declarative model specification registry and builder dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sqli_fusion.config import ProjectConfig

EXPECTED_NEW_PARAMS: dict[str, int] = {
    "B1_Lexical_Only": 45_885,
    "B2_BERT_Retrained": 99_329,
    "C4_BERT_Raw": 99_329,
    "H1_Symmetric_Concat": 401_213,
    "A1_GateOnly": 426_429,
    "A2_Gate_ModDrop": 426_429,
    "A3_Gate_ModDrop_Aux": 426_687,
    "H2_Gated_Hybrid": 426_687,
}


@dataclass(frozen=True)
class ModelSpec:
    """Immutable model specification loaded from configs/models.yaml."""

    model_id: str
    suite: str
    family: str
    input_view: str
    fusion_mode: str
    use_mod_drop: bool
    use_aux_heads: bool
    lambda_gate: float
    expected_new_params: int | None
    description: str


def load_model_specs(cfg: ProjectConfig) -> dict[str, ModelSpec]:
    """Load all declarative model specifications from ProjectConfig."""
    raw_models = cfg.models["models"]
    specs: dict[str, ModelSpec] = {}
    for model_id, entry in raw_models.items():
        specs[model_id] = ModelSpec(
            model_id=model_id,
            suite=str(entry["suite"]),
            family=str(entry["family"]),
            input_view=str(entry["input_view"]),
            fusion_mode=str(entry["fusion_mode"]),
            use_mod_drop=bool(entry["use_mod_drop"]),
            use_aux_heads=bool(entry["use_aux_heads"]),
            lambda_gate=float(entry["lambda_gate"]),
            expected_new_params=(
                int(entry["expected_new_params"])
                if entry.get("expected_new_params") is not None
                else None
            ),
            description=str(entry.get("description", "")),
        )
    return specs


def count_new_params(model: Any) -> int:
    """Count trainable parameters excluding any weights belonging to ``model.bert``."""
    bert_module = getattr(model, "bert", None)
    bert_param_ids: set[int] = (
        {id(p) for p in bert_module.parameters()} if bert_module is not None else set()
    )
    total = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "bert" or name.startswith("bert.") or id(param) in bert_param_ids:
            continue
        total += int(param.numel())
    return total


def build_model(model_id: str, cfg: ProjectConfig, *, bert_model: Any = None) -> Any:
    """Dispatch PyTorch model construction by ``model_id`` and assert exact new parameter count."""
    specs = load_model_specs(cfg)
    if model_id not in specs:
        raise KeyError(f"Unknown model_id {model_id!r}. Valid IDs: {sorted(specs)}")
    spec = specs[model_id]

    from sqli_fusion.models.architectures import (
        BertClassifierNet,
        HybridSQLiNet,
        LexicalOnlyNet,
    )

    transformer_cfg = cfg.training.get("transformer", {})
    hybrid_cfg = cfg.training.get("hybrid_defaults", {})
    backbone_name = str(transformer_cfg.get("backbone", "bert-base-uncased"))
    lex_dim = int(cfg.features.get("expected_dim", 30))

    d1 = int(hybrid_cfg.get("d1", 128))
    d2 = int(hybrid_cfg.get("d2", 128))
    bottleneck_hidden = int(hybrid_cfg.get("bert_bottleneck_hidden", 256))
    bert_dropout = float(hybrid_cfg.get("bert_dropout", 0.20))
    lex_dropout = float(hybrid_cfg.get("lex_dropout", 0.15))
    gate_dropout = float(hybrid_cfg.get("gate_dropout", 0.15))
    head_dropout = float(hybrid_cfg.get("head_dropout", 0.20))
    head_hidden = int(hybrid_cfg.get("head_hidden", 64))
    p_drop_bert = float(hybrid_cfg.get("p_drop_bert", 0.20))
    p_drop_lex = float(hybrid_cfg.get("p_drop_lex", 0.10))

    if spec.family == "lexical_mlp":
        model: Any = LexicalOnlyNet(
            in_dim=lex_dim,
            hidden_dim=d2,
            head_hidden=head_hidden,
            lex_dropout=lex_dropout,
            head_dropout=head_dropout,
        )
    elif spec.family == "bert":
        model = BertClassifierNet(
            backbone_name=backbone_name,
            bert_model=bert_model,
        )
    elif spec.family == "hybrid":
        model = HybridSQLiNet(
            fusion_mode=spec.fusion_mode,
            use_mod_drop=spec.use_mod_drop,
            use_aux_heads=spec.use_aux_heads,
            p_drop_bert=p_drop_bert,
            p_drop_lex=p_drop_lex,
            backbone_name=backbone_name,
            bert_model=bert_model,
            lex_dim=lex_dim,
            bottleneck_hidden=bottleneck_hidden,
            d1=d1,
            d2=d2,
            bert_dropout=bert_dropout,
            lex_dropout=lex_dropout,
            gate_dropout=gate_dropout,
            head_dropout=head_dropout,
            head_hidden=head_hidden,
        )
    else:
        raise ValueError(
            f"Model {spec.model_id!r} (family={spec.family!r}) is not a PyTorch architecture "
            "built by build_model()."
        )

    if spec.expected_new_params is not None:
        actual = count_new_params(model)
        if actual != spec.expected_new_params:
            raise AssertionError(
                f"Parameter count mismatch for {spec.model_id}: "
                f"expected {spec.expected_new_params:,}, got {actual:,}"
            )

    return model


__all__ = [
    "EXPECTED_NEW_PARAMS",
    "ModelSpec",
    "build_model",
    "count_new_params",
    "load_model_specs",
]
