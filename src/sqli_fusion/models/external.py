"""External baseline adapters: nitvob/sqli-detector (B0/C1) & LightGBM (C2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import sparse

_DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "max_depth": 6,
    "num_leaves": 31,
    "scale_pos_weight": 2.0,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "verbose": -1,
}


def run_nitvob_baseline(
    texts: list[str],
    *,
    repo_url: str,
    pinned_sha: str | None = None,
) -> Any:
    """Run pinned nitvob/sqli-detector (or B0_Nitvob_Repro if weights are absent)."""
    raise NotImplementedError(
        "B0_Nitvob_Repro runs on GPU during Phase 3/4 — pinned assets live in data/raw/nitvob/."
    )


def _resolve_lgbm_params(cfg: Any | None, seed: int) -> dict[str, Any]:
    """Extract LightGBM hyperparameters from ProjectConfig or mapping."""
    overrides: Mapping[str, Any] = {}
    if cfg is not None:
        training = getattr(cfg, "training", None)
        if isinstance(training, Mapping):
            lgbm_section = training.get("lightgbm")
            if isinstance(lgbm_section, Mapping):
                overrides = lgbm_section
        elif isinstance(cfg, Mapping):
            if isinstance(cfg.get("training"), Mapping) and isinstance(
                cfg["training"].get("lightgbm"), Mapping
            ):
                overrides = cfg["training"]["lightgbm"]
            elif isinstance(cfg.get("lightgbm"), Mapping):
                overrides = cfg["lightgbm"]
            else:
                overrides = cfg

    params = dict(_DEFAULT_LGBM_PARAMS)
    for key, value in overrides.items():
        params[key] = value
    if "random_state" not in overrides:
        params["random_state"] = int(seed)
    return params


def _as_feature_matrix(X: Any) -> Any:
    """Preserve sparse matrices and coerce dense arrays/DataFrames to float32 ndarray."""
    if sparse.issparse(X):
        return X
    return np.asarray(X, dtype=np.float32)


def _extract_features(eval_value: Any) -> Any:
    """Accept either (X, y) tuple or X matrix for an evaluation split."""
    raw_x = eval_value[0] if isinstance(eval_value, tuple) and len(eval_value) == 2 else eval_value
    return _as_feature_matrix(raw_x)


def train_lightgbm_control(
    X_train: Any,
    y_train: Any,
    eval_sets: Mapping[str, Any],
    *,
    seed: int = 42,
    cfg: Any | None = None,
) -> dict[str, Any]:
    """Train C2_B1_LightGBM tabular baseline on k=30 lexical features.

    Parameters
    ----------
    X_train:
        Training feature matrix of shape ``(n_samples, n_features)``.
    y_train:
        Binary integer labels aligned with ``X_train``.
    eval_sets:
        Mapping of split name to either ``(X, y)`` or ``X``.
    seed:
        Random seed for ``LGBMClassifier``.
    cfg:
        Optional ``ProjectConfig`` or mapping containing ``training.lightgbm`` overrides.

    Returns
    -------
    dict[str, Any]
        ``{"logits": {name: float32 array}, "feature_importances": list[float],
        "n_train": int, "params": dict}``.
    """
    import lightgbm as lgb

    X_tr = _as_feature_matrix(X_train)
    y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
    if X_tr.shape[0] == 0:
        raise ValueError("X_train must be non-empty.")
    if X_tr.shape[0] != y_tr.size:
        raise ValueError(
            f"X_train rows ({X_tr.shape[0]}) != y_train length ({y_tr.size})."
        )

    params = _resolve_lgbm_params(cfg, seed)
    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr)

    logits: dict[str, np.ndarray] = {}
    for split_name, eval_value in eval_sets.items():
        X_eval = _extract_features(eval_value)
        raw_margin = np.asarray(model.predict(X_eval, raw_score=True), dtype=np.float32)
        logits[str(split_name)] = raw_margin

    feature_importances = [float(v) for v in model.feature_importances_]
    return {
        "logits": logits,
        "feature_importances": feature_importances,
        "n_train": int(X_tr.shape[0]),
        "params": params,
    }


__all__ = ["run_nitvob_baseline", "train_lightgbm_control"]
