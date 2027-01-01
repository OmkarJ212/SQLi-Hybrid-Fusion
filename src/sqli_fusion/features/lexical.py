"""Exact k=30 lexical feature extractor with 5-fold OOF Block A & safe scaling (Step 2)."""

from __future__ import annotations

from typing import Any


class MaskedMeanStdTanhScaler:
    """Train-only Mean/Std scaler with sigma_floor=0.05, constant masking, and 5*tanh(z/5)."""

    def __init__(
        self,
        *,
        sigma_floor: float = 0.05,
        constant_eps: float = 1.0e-6,
        tanh_bound: float = 5.0,
    ) -> None:
        self.sigma_floor = sigma_floor
        self.constant_eps = constant_eps
        self.tanh_bound = tanh_bound
        self.mean_: Any = None
        self.std_: Any = None
        self.mask_: Any = None

    def fit(self, X: Any) -> "MaskedMeanStdTanhScaler":
        raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §2.3.")

    def transform(self, X: Any) -> Any:
        raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §2.3.")


def extract_oof_lexical_features(
    train_df: Any,
    eval_dfs: dict[str, Any],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Compute 5-fold StratifiedGroupKFold OOF Block A counts on D_train + Blocks B/C."""
    raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §2.2–2.3.")


__all__ = ["MaskedMeanStdTanhScaler", "extract_oof_lexical_features"]
