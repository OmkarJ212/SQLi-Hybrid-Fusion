"""Declarative model specification registry and builder dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sqli_fusion.config import ProjectConfig

EXPECTED_NEW_PARAMS: dict[str, int] = {
    "B1_Lexical_Only": 45_885,
    "B2_BERT_Retrained": 99_329,
    "H1_Symmetric_Concat": 401_213,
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


def build_model(model_id: str, cfg: ProjectConfig) -> Any:
    """Dispatch model construction by model_id (implemented in Step 3)."""
    specs = load_model_specs(cfg)
    if model_id not in specs:
        raise KeyError(f"Unknown model_id {model_id!r}. Valid IDs: {sorted(specs)}")
    spec = specs[model_id]
    raise NotImplementedError(
        f"Model builder for {spec.model_id} (family={spec.family}) is pending Step 3 "
        "— see SQLi_Hybrid_Spec.md §3 & §5."
    )


__all__ = [
    "EXPECTED_NEW_PARAMS",
    "ModelSpec",
    "build_model",
    "load_model_specs",
]
