"""External baseline adapters: nitvob/sqli-detector (B0/C1) & LightGBM (C2)."""

from __future__ import annotations

from typing import Any


def run_nitvob_baseline(
    texts: list[str],
    *,
    repo_url: str,
    pinned_sha: str | None = None,
) -> Any:
    """Run pinned nitvob/sqli-detector (or B0_Nitvob_Repro if weights are absent)."""
    raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §1 & §4.2.")


def train_lightgbm_control(
    X_train: Any,
    y_train: Any,
    eval_sets: dict[str, tuple[Any, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Train C2_B1_LightGBM tabular baseline on k=30 lexical features."""
    raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §4.3.")


__all__ = ["run_nitvob_baseline", "train_lightgbm_control"]
