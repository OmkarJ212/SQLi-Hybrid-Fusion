"""Stage-0 Empirical Difficulty Probe runner & B1_Lexical_Only PyTorch trainer (Step 2)."""

from __future__ import annotations

import csv
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from sqli_fusion import SPEC_VERSION
from sqli_fusion.config import compute_config_hash
from sqli_fusion.evaluation.calibration import (
    apply_platt,
    fit_platt_calibrator,
    select_threshold_at_fpr,
)
from sqli_fusion.evaluation.metrics import (
    compute_hard_neg_metrics,
    compute_per_tamper_breakdown,
    compute_slice_metrics,
)
from sqli_fusion.features.lexical import (
    extract_oof_lexical_features,
    load_lexical_cache,
    save_lexical_cache,
)
from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM, FEATURE_NAMES
from sqli_fusion.features.tfidf import run_char_tfidf_logreg
from sqli_fusion.models.external import train_lightgbm_control
from sqli_fusion.provenance import (
    RunTracker,
    atomic_write_json,
    make_run_id,
    sha256_file,
    utc_now_iso,
)

if TYPE_CHECKING:
    from sqli_fusion.config import ProjectConfig

STANDARD_EVAL_SPLITS: tuple[str, ...] = (
    "D_val",
    "T_unseen_tamper",
    "T_unseen_domain",
    "T_double_ood",
)
HARD_NEG_SPLIT: str = "T_hard_neg"
LOFO_EVAL_SPLITS: tuple[str, ...] = ("D_val", "T_lofo")
PRED_META_COLUMNS: tuple[str, ...] = (
    "domain",
    "label",
    "norm_hash",
    "query_template_id",
    "attack_id",
    "attack_technique",
    "attack_stage",
    "attack_status",
    "statement_type",
    "tamper_method",
    "tamper_family",
    "stratum",
    "source",
)


def _resolve_b1_hyperparams(cfg: Any | None) -> dict[str, Any]:
    """Extract B1_Lexical_Only hyperparameters from ProjectConfig or mapping."""
    training: Mapping[str, Any] = {}
    if cfg is not None:
        raw_training = getattr(cfg, "training", None)
        if isinstance(raw_training, Mapping):
            training = raw_training
        elif isinstance(cfg, Mapping):
            training = (
                cfg["training"] if isinstance(cfg.get("training"), Mapping) else cfg
            )

    lex_cfg = training.get("lexical_mlp", {}) if isinstance(training, Mapping) else {}
    loss_cfg = training.get("loss", {}) if isinstance(training, Mapping) else {}
    hyb_cfg = training.get("hybrid_defaults", {}) if isinstance(training, Mapping) else {}
    tr_cfg = training.get("transformer", {}) if isinstance(training, Mapping) else {}

    return {
        "epochs": int(lex_cfg.get("epochs", 15)),
        "batch_size": int(lex_cfg.get("batch_size", 128)),
        "lr": float(lex_cfg.get("lr", 1.0e-3)),
        "min_lr": float(lex_cfg.get("min_lr", 1.0e-5)),
        "weight_decay": float(lex_cfg.get("weight_decay", 0.01)),
        "pos_weight": float(loss_cfg.get("pos_weight", 2.0)),
        "grad_clip": float(tr_cfg.get("grad_clip", 1.0)),
        "betas": tuple(float(b) for b in tr_cfg.get("betas", (0.9, 0.999))),
        "adam_eps": float(tr_cfg.get("adam_eps", 1.0e-8)),
        "hidden_dim": int(hyb_cfg.get("d2", 128)),
        "head_hidden": int(hyb_cfg.get("head_hidden", 64)),
        "lex_dropout": float(hyb_cfg.get("lex_dropout", 0.15)),
        "head_dropout": float(hyb_cfg.get("head_dropout", 0.20)),
    }


def _extract_feature_array(value: Any) -> np.ndarray:
    """Accept either an array or a ``(X, y)`` tuple and return a float32 2D array."""
    raw = value[0] if isinstance(value, tuple) and len(value) == 2 else value
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}")
    return arr


def _build_adamw_param_groups(
    model: Any,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Apply weight decay strictly to 2D+ weights; 0.0 on biases, LayerNorm, ElementwiseAffine."""
    import torch.nn as nn

    from sqli_fusion.models.components import ElementwiseAffine

    no_decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, ElementwiseAffine)):
            for param in module.parameters(recurse=False):
                no_decay_ids.add(id(param))

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in no_decay_ids or param.ndim < 2 or name.endswith(".bias") or name == "bias":
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _predict_logits_batched(
    model: Any,
    X: np.ndarray,
    *,
    device: Any,
    batch_size: int = 2048,
) -> np.ndarray:
    """Run deterministic inference in chunks and return 1D float32 logits."""
    import torch

    model.eval()
    chunks: list[np.ndarray] = []
    n_rows = X.shape[0]
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            batch_x = torch.from_numpy(
                np.ascontiguousarray(X[start : start + batch_size], dtype=np.float32)
            ).to(device)
            logits = model(batch_x).squeeze(-1).detach().cpu().numpy()
            chunks.append(np.asarray(logits, dtype=np.float32).reshape(-1))
    if not chunks:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def train_b1_lexical_mlp(
    X_train: Any,
    y_train: Any,
    X_eval_dict: Mapping[str, Any],
    y_val: Any,
    *,
    seed: int = 42,
    cfg: Any | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train ``B1_Lexical_Only`` (``LexicalOnlyNet``, 45,885 params) per Spec v3.1 §3.2.

    Uses ``BCEWithLogitsLoss(pos_weight=2.0)``, 15 epochs, ``batch_size=128``,
    ``AdamW(lr=1e-3, wd=0.01 on 2D+ weights / 0.0 on biases, LayerNorm, ElementwiseAffine)``,
    ``CosineAnnealingLR(eta_min=1e-5)``, and ``clip_grad_norm_(1.0)``.
    Evaluates ``D_val`` PR-AUC after every epoch and keeps the best-epoch weights in memory.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from sqli_fusion.models.architectures import LexicalOnlyNet

    if "D_val" not in X_eval_dict:
        raise KeyError("X_eval_dict must include 'D_val' for per-epoch PR-AUC model selection.")

    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)

    X_tr = _extract_feature_array(X_train)
    y_tr = np.asarray(y_train, dtype=np.float32).reshape(-1)
    y_va = np.asarray(y_val, dtype=np.int64).reshape(-1)
    if X_tr.shape[0] == 0:
        raise ValueError("X_train must be non-empty.")
    if X_tr.shape[0] != y_tr.size:
        raise ValueError(f"X_train rows ({X_tr.shape[0]}) != y_train length ({y_tr.size}).")

    eval_arrays = {str(k): _extract_feature_array(v) for k, v in X_eval_dict.items()}
    X_va = eval_arrays["D_val"]
    if X_va.shape[0] != y_va.size:
        raise ValueError(f"D_val rows ({X_va.shape[0]}) != y_val length ({y_va.size}).")

    hp = _resolve_b1_hyperparams(cfg)
    dev = torch.device(device)

    model = LexicalOnlyNet(
        in_dim=int(X_tr.shape[1]),
        hidden_dim=hp["hidden_dim"],
        head_hidden=hp["head_hidden"],
        lex_dropout=hp["lex_dropout"],
        head_dropout=hp["head_dropout"],
    ).to(dev)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([hp["pos_weight"]], dtype=torch.float32, device=dev)
    )
    param_groups = _build_adamw_param_groups(model, hp["weight_decay"])
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=hp["lr"],
        betas=hp["betas"],
        eps=hp["adam_eps"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=hp["epochs"],
        eta_min=hp["min_lr"],
    )

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)),
    )
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed_int)
    loader = DataLoader(
        dataset,
        batch_size=hp["batch_size"],
        shuffle=True,
        drop_last=False,
        generator=loader_gen,
    )

    best_val_pr_auc = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    val_history: list[float] = []
    val_has_both_classes = len(np.unique(y_va)) >= 2

    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(dev)
            batch_y = batch_y.to(dev).unsqueeze(-1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp["grad_clip"])
            optimizer.step()
        scheduler.step()

        val_logits = _predict_logits_batched(model, X_va, device=dev)
        val_pr_auc = (
            float(average_precision_score(y_va, val_logits))
            if val_has_both_classes
            else float("nan")
        )
        val_history.append(val_pr_auc)
        score_for_cmp = val_pr_auc if math.isfinite(val_pr_auc) else -1.0
        if best_state is None or score_for_cmp > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(dev)

    logits_out = {
        split_name: _predict_logits_batched(model, X_split, device=dev)
        for split_name, X_split in eval_arrays.items()
    }

    return {
        "logits": logits_out,
        "best_epoch": int(best_epoch),
        "best_val_pr_auc": float(best_val_pr_auc),
        "param_count": param_count,
        "val_pr_auc_history": val_history,
        "seed": seed_int,
        "hyperparams": hp,
    }


def _extract_finite_metric(
    model_entry: Mapping[str, Any] | None,
    section: str,
    split_name: str,
    metric_key: str,
) -> float | None:
    """Safely look up a finite scalar metric from nested or flat summary dictionaries."""
    if not isinstance(model_entry, Mapping):
        return None
    candidates: list[Any] = []
    sec = model_entry.get(section)
    if isinstance(sec, Mapping):
        sub = sec.get(split_name)
        if isinstance(sub, Mapping) and metric_key in sub:
            candidates.append(sub[metric_key])
    direct = model_entry.get(split_name)
    if isinstance(direct, Mapping) and metric_key in direct:
        candidates.append(direct[metric_key])
    if section == "lofo":
        for alt in (f"LOFO_{split_name}", f"lofo_{split_name}"):
            alt_map = model_entry.get(alt)
            if isinstance(alt_map, Mapping) and metric_key in alt_map:
                candidates.append(alt_map[metric_key])

    for val in candidates:
        if val is None or isinstance(val, bool):
            continue
        fval = float(val)
        if math.isfinite(fval):
            return fval
    return None


def _safe_mean(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return 0.5 * (a + b)


def evaluate_stage0_gate(
    summary_metrics: dict[str, Any],
    eval_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate exact ``SQLi_Hybrid_Spec.md`` v3.1 §4.1 Stage-0 Rules 1 & 2.

    Rule 1 (``promote_lofo_and_hard_neg``):
      ``B0b_CharTFIDF_LR`` achieves ``PR-AUC >= 0.985`` on BOTH ``T_unseen_tamper``
      AND ``T_unseen_domain``, OR ``PR-AUC >= 0.985`` on ``T_double_ood``.

    Rule 2 (``stop_and_simplify``):
      ``B0b_CharTFIDF_LR`` OR ``C2_B1_LightGBM`` achieves ALL THREE:
      - ``mean(PR-AUC_LOFO_F2, PR-AUC_LOFO_F4) >= 0.980``
      - ``T_hard_neg overall_fpr <= 0.020``
      - ``mean(TPR_LOFO_F2@tau*, TPR_LOFO_F4@tau*) >= 0.95``

    Verdict precedence: ``STOP_OR_SIMPLIFY`` > ``PROMOTE_LOFO_HARD_NEG`` >
    ``PROCEED_STANDARD_HYBRID``.
    """
    gate_cfg = (
        eval_cfg["stage0_gate"]
        if isinstance(eval_cfg.get("stage0_gate"), Mapping)
        else eval_cfg
    )
    promote_thresh = float(gate_cfg.get("promote_lofo_pr_auc_thresh", 0.985))
    stop_pr_auc_thresh = float(gate_cfg.get("stop_lofo_pr_auc_thresh", 0.980))
    stop_fpr_thresh = float(gate_cfg.get("stop_hard_neg_fpr_thresh", 0.020))
    stop_tpr_thresh = float(gate_cfg.get("stop_lofo_tpr_thresh", 0.95))

    # Rule 1: evaluated on B0b_CharTFIDF_LR
    b0b = summary_metrics.get("B0b_CharTFIDF_LR")
    tamper_pr = _extract_finite_metric(b0b, "standard", "T_unseen_tamper", "pr_auc")
    domain_pr = _extract_finite_metric(b0b, "standard", "T_unseen_domain", "pr_auc")
    double_pr = _extract_finite_metric(b0b, "standard", "T_double_ood", "pr_auc")

    both_single_ood_ge = (
        tamper_pr is not None
        and domain_pr is not None
        and tamper_pr >= promote_thresh
        and domain_pr >= promote_thresh
    )
    double_ood_ge = double_pr is not None and double_pr >= promote_thresh
    rule1_triggered = bool(both_single_ood_ge or double_ood_ge)

    # Rule 2: evaluated on B0b_CharTFIDF_LR OR C2_B1_LightGBM
    rule2_per_model: dict[str, dict[str, Any]] = {}
    rule2_triggered_by: list[str] = []
    for model_id in ("B0b_CharTFIDF_LR", "C2_B1_LightGBM"):
        entry = summary_metrics.get(model_id)
        f2_pr = _extract_finite_metric(entry, "lofo", "F2", "pr_auc")
        f4_pr = _extract_finite_metric(entry, "lofo", "F4", "pr_auc")
        mean_lofo_pr = _safe_mean(f2_pr, f4_pr)

        f2_tpr = _extract_finite_metric(entry, "lofo", "F2", "tpr_at_tau")
        f4_tpr = _extract_finite_metric(entry, "lofo", "F4", "tpr_at_tau")
        mean_lofo_tpr = _safe_mean(f2_tpr, f4_tpr)

        hn_fpr = _extract_finite_metric(entry, "standard", HARD_NEG_SPLIT, "overall_fpr")

        pr_auc_met = mean_lofo_pr is not None and mean_lofo_pr >= stop_pr_auc_thresh
        hn_fpr_met = hn_fpr is not None and hn_fpr <= stop_fpr_thresh
        lofo_tpr_met = mean_lofo_tpr is not None and mean_lofo_tpr >= stop_tpr_thresh
        model_triggered = bool(pr_auc_met and hn_fpr_met and lofo_tpr_met)
        if model_triggered:
            rule2_triggered_by.append(model_id)

        rule2_per_model[model_id] = {
            "lofo_f2_pr_auc": f2_pr,
            "lofo_f4_pr_auc": f4_pr,
            "lofo_f2_f4_mean_pr_auc": mean_lofo_pr,
            "lofo_f2_tpr_at_tau": f2_tpr,
            "lofo_f4_tpr_at_tau": f4_tpr,
            "lofo_f2_f4_mean_tpr_at_tau": mean_lofo_tpr,
            "hard_neg_overall_fpr": hn_fpr,
            "pr_auc_met": bool(pr_auc_met),
            "hard_neg_fpr_met": bool(hn_fpr_met),
            "lofo_tpr_met": bool(lofo_tpr_met),
            "triggered": model_triggered,
        }

    rule2_triggered = len(rule2_triggered_by) > 0
    if rule2_triggered:
        verdict = "STOP_OR_SIMPLIFY"
        recommended_endpoint_1 = "descoped_lightweight"
    elif rule1_triggered:
        verdict = "PROMOTE_LOFO_HARD_NEG"
        recommended_endpoint_1 = "T_lofo_F2_F4_mean_pr_auc"
    else:
        verdict = "PROCEED_STANDARD_HYBRID"
        recommended_endpoint_1 = "T_double_ood_pr_auc"

    return {
        "verdict": verdict,
        "promote_lofo_and_hard_neg": rule1_triggered,
        "stop_and_simplify": rule2_triggered,
        "recommended_endpoint_1": recommended_endpoint_1,
        "thresholds": {
            "promote_lofo_pr_auc_thresh": promote_thresh,
            "stop_lofo_pr_auc_thresh": stop_pr_auc_thresh,
            "stop_hard_neg_fpr_thresh": stop_fpr_thresh,
            "stop_lofo_tpr_thresh": stop_tpr_thresh,
        },
        "rule1_details": {
            "model": "B0b_CharTFIDF_LR",
            "t_unseen_tamper_pr_auc": tamper_pr,
            "t_unseen_domain_pr_auc": domain_pr,
            "t_double_ood_pr_auc": double_pr,
            "both_single_ood_ge_thresh": bool(both_single_ood_ge),
            "double_ood_ge_thresh": bool(double_ood_ge),
            "triggered": rule1_triggered,
        },
        "rule2_details": {
            "triggered_by": rule2_triggered_by,
            "per_model": rule2_per_model,
            "triggered": rule2_triggered,
        },
    }


def _load_standard_splits(
    processed_dir: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    std_dir = processed_dir / "standard"
    train_path = std_dir / "D_train.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen standard split {train_path}. Run `sqli-fusion audit` first."
        )
    train_df = pd.read_parquet(train_path)
    eval_dfs: dict[str, pd.DataFrame] = {}
    for split_name in STANDARD_EVAL_SPLITS:
        path = std_dir / f"{split_name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing frozen standard split {path}. Run `sqli-fusion audit` first."
            )
        eval_dfs[split_name] = pd.read_parquet(path)

    hn_path = std_dir / f"{HARD_NEG_SPLIT}.parquet"
    if hn_path.is_file():
        hn_df = pd.read_parquet(hn_path)
        if len(hn_df) > 0:
            eval_dfs[HARD_NEG_SPLIT] = hn_df
    return train_df, eval_dfs


def _load_lofo_splits(
    processed_dir: Path,
    fold: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    fold_dir = processed_dir / "lofo" / fold
    train_path = fold_dir / "D_train.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen LOFO split {train_path}. Run `sqli-fusion audit` first."
        )
    train_df = pd.read_parquet(train_path)
    eval_dfs: dict[str, pd.DataFrame] = {}
    for split_name in LOFO_EVAL_SPLITS:
        path = fold_dir / f"{split_name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing frozen LOFO split {path}. Run `sqli-fusion audit` first."
            )
        eval_dfs[split_name] = pd.read_parquet(path)
    return train_df, eval_dfs


def _get_or_extract_lexical(
    train_df: pd.DataFrame,
    eval_dfs: Mapping[str, pd.DataFrame],
    cache_dir: Path,
    *,
    n_folds: int,
    seed: int,
    max_lex_bytes: int,
    force_recompute: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    expected_splits = set(eval_dfs.keys())
    if not force_recompute and cache_dir.is_dir():
        try:
            cached_train, cached_eval, cached_meta = load_lexical_cache(cache_dir)
            if (
                cached_train.shape == (len(train_df), EXPECTED_FEATURE_DIM)
                and expected_splits.issubset(cached_eval.keys())
                and all(
                    cached_eval[k].shape == (len(eval_dfs[k]), EXPECTED_FEATURE_DIM)
                    for k in expected_splits
                )
            ):
                return (
                    np.asarray(cached_train, dtype=np.float32),
                    {k: np.asarray(cached_eval[k], dtype=np.float32) for k in eval_dfs},
                    dict(cached_meta),
                )
        except (FileNotFoundError, KeyError, ValueError):
            pass

    X_train, X_eval, meta = extract_oof_lexical_features(
        train_df,
        dict(eval_dfs),
        n_folds=n_folds,
        seed=seed,
        max_lex_bytes=max_lex_bytes,
    )
    save_lexical_cache(cache_dir, X_train, X_eval, meta)
    return (
        np.asarray(X_train, dtype=np.float32),
        {k: np.asarray(v, dtype=np.float32) for k, v in X_eval.items()},
        dict(meta),
    )


def _write_predictions_parquet(
    run_dir: Path,
    split_name: str,
    df: pd.DataFrame,
    logits: np.ndarray,
    *,
    tau_star: float,
    platt_params: Mapping[str, Any],
) -> pd.DataFrame:
    preds_dir = run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    z = np.asarray(logits, dtype=np.float32).reshape(-1)
    if z.size != len(df):
        raise ValueError(
            f"Logit count ({z.size}) != DataFrame length ({len(df)}) for split {split_name}"
        )

    keep_cols = [c for c in PRED_META_COLUMNS if c in df.columns]
    out_df = df[keep_cols].reset_index(drop=True).copy()
    out_df["logit"] = z
    out_df["prob_cal"] = apply_platt(
        z, float(platt_params["a"]), float(platt_params["b"])
    ).astype(np.float32)
    out_df["pred_at_tau"] = (z > float(tau_star)).astype(np.int8)

    out_path = preds_dir / f"{split_name}.parquet"
    out_df.to_parquet(out_path, index=False)
    return out_df


def _evaluate_and_save_run(
    *,
    tracker: RunTracker,
    eval_dfs: Mapping[str, pd.DataFrame],
    logits_by_split: Mapping[str, np.ndarray],
    eval_cfg: Mapping[str, Any],
    seed: int,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    val_fpr_target = float(eval_cfg.get("val_fpr_target", 0.01))
    matched_fpr_targets = tuple(
        float(t) for t in eval_cfg.get("matched_fpr_targets", (0.005, 0.01))
    )
    platt_folds = int(eval_cfg.get("platt_oof_diagnostic_folds", 5))

    val_df = eval_dfs["D_val"]
    val_logits = np.asarray(logits_by_split["D_val"], dtype=np.float64).reshape(-1)
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    val_benign = val_logits[val_labels == 0]

    tau_star = select_threshold_at_fpr(val_benign, target_fpr=val_fpr_target)
    platt = fit_platt_calibrator(
        val_logits,
        val_labels,
        diagnostic_folds=platt_folds,
        seed=seed,
    )

    split_metrics: dict[str, dict[str, float]] = {}
    pred_dfs: dict[str, pd.DataFrame] = {}
    for split_name, df in eval_dfs.items():
        z = np.asarray(logits_by_split[split_name], dtype=np.float32).reshape(-1)
        pred_dfs[split_name] = _write_predictions_parquet(
            tracker.run_dir,
            split_name,
            df,
            z,
            tau_star=tau_star,
            platt_params=platt,
        )
        if split_name == HARD_NEG_SPLIT:
            strata = df["stratum"] if "stratum" in df.columns else df["domain"]
            split_metrics[split_name] = compute_hard_neg_metrics(
                z, strata, tau_star=tau_star
            )
        else:
            split_metrics[split_name] = compute_slice_metrics(
                z,
                df["label"].to_numpy(dtype=np.int64),
                tau_star=tau_star,
                matched_fpr_targets=matched_fpr_targets,
                platt_params=platt,
            )

    per_tamper_df: pd.DataFrame | None = None
    if "T_double_ood" in pred_dfs:
        per_tamper_df = compute_per_tamper_breakdown(
            pred_dfs["T_double_ood"],
            tau_star=tau_star,
            fpr_target=val_fpr_target,
        )

    extra_payload: dict[str, Any] = {
        "tau_star": float(tau_star),
        "val_fpr_target": val_fpr_target,
        "platt": platt,
    }
    if extra_meta:
        extra_payload.update(extra_meta)

    tracker.mark_completed(metrics=split_metrics, extra=extra_payload)
    return {
        "run_id": tracker.run_id,
        "tau_star": float(tau_star),
        "platt": platt,
        "metrics": split_metrics,
        "per_tamper": per_tamper_df,
    }


def _aggregate_seed_runs(
    seed_results: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Average per-split numeric metrics across seeds and record sample std as ``{key}_std``."""
    if not seed_results:
        return {}
    splits = list(seed_results[0]["metrics"].keys())
    aggregated: dict[str, dict[str, float]] = {}
    for split_name in splits:
        keys = list(seed_results[0]["metrics"][split_name].keys())
        agg_split: dict[str, float] = {}
        for key in keys:
            vals = [
                float(res["metrics"][split_name][key])
                for res in seed_results
                if key in res["metrics"][split_name]
                and math.isfinite(float(res["metrics"][split_name][key]))
            ]
            if vals:
                agg_split[key] = float(np.mean(vals))
                agg_split[f"{key}_std"] = (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                )
            else:
                agg_split[key] = float("nan")
                agg_split[f"{key}_std"] = float("nan")
        aggregated[split_name] = agg_split
    return aggregated


def _fmt_metric(
    metrics: Mapping[str, Any] | None,
    key: str,
    *,
    std_key: str | None = None,
    as_pct: bool = False,
) -> str:
    if not isinstance(metrics, Mapping) or key not in metrics:
        return "n/a"
    val = metrics[key]
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    fval = float(val)
    if std_key and std_key in metrics:
        sval = metrics[std_key]
        if sval is not None and math.isfinite(float(sval)) and float(sval) > 0.0:
            if as_pct:
                return f"{fval * 100:.2f}% +/- {float(sval) * 100:.2f}%"
            return f"{fval:.4f} +/- {float(sval):.4f}"
    return f"{fval * 100:.2f}%" if as_pct else f"{fval:.4f}"


def _extract_top_tokens(
    meta: Mapping[str, Any],
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Pull top w_sql / w_ben tokens from lexical extractor metadata if present."""
    sources = [meta]
    for subkey in (
        "block_a_full_counts",
        "block_a",
        "block_a_diagnostics",
        "diagnostics",
        "lexicon_weights",
    ):
        sub = meta.get(subkey)
        if isinstance(sub, Mapping):
            sources.append(sub)

    def _parse_pairs(raw: Any) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                try:
                    out.append((str(k), float(v)))
                except (TypeError, ValueError):
                    continue
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                if isinstance(item, Mapping):
                    tok = item.get("token", item.get("term", ""))
                    wt = item.get("weight", item.get("w_sql", item.get("w_ben", item.get("score"))))
                    if tok and wt is not None:
                        out.append((str(tok), float(wt)))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    out.append((str(item[0]), float(item[1])))
        return out

    top_sql: list[tuple[str, float]] = []
    top_ben: list[tuple[str, float]] = []
    for src in sources:
        if not top_sql:
            for k in ("top_w_sql", "top_sql_tokens", "top_w_sql_tokens"):
                if k in src:
                    top_sql = _parse_pairs(src[k])
                    if top_sql:
                        break
        if not top_ben:
            for k in ("top_w_ben", "top_ben_tokens", "top_w_ben_tokens"):
                if k in src:
                    top_ben = _parse_pairs(src[k])
                    if top_ben:
                        break
    return top_sql[:15], top_ben[:15]


def _write_per_tamper_csv(
    path: Path,
    per_tamper_by_model: Mapping[str, pd.DataFrame],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for model_id, df in per_tamper_by_model.items():
        if df is None or df.empty:
            continue
        tagged = df.copy()
        tagged.insert(0, "model_id", model_id)
        frames.append(tagged)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(path, index=False)
    else:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "model_id",
                    "group_type",
                    "group_value",
                    "n_attacks",
                    "recall_at_tau",
                    "recall_at_fpr_010",
                ]
            )


def _render_stage0_markdown(
    *,
    summary_metrics: Mapping[str, Any],
    gate_decision: Mapping[str, Any],
    standard_meta: Mapping[str, Any],
    per_tamper_by_model: Mapping[str, pd.DataFrame],
    fast_folds: Sequence[str],
    b1_seeds: Sequence[int],
    provenance: Mapping[str, Any],
) -> str:
    models = ("B0b_CharTFIDF_LR", "C2_B1_LightGBM", "B1_Lexical_Only")
    lines: list[str] = [
        "# Stage-0 Empirical Difficulty Probe Report (Spec v3.1 §4.1)",
        "",
        "## Provenance",
        f"- **Generated (UTC):** `{provenance['generated_at']}`",
        f"- **Spec Version:** `{provenance['spec_version']}`",
        f"- **Config Hash:** `{provenance['config_hash']}`",
        f"- **Data Manifest Hash:** `{provenance['data_manifest_hash'] or 'n/a'}`",
        f"- **Lexical Manifest Hash:** `{provenance['lexical_manifest_hash']}`",
        f"- **B1_Lexical_Only Seeds (Standard):** `{list(b1_seeds)}`",
        f"- **LOFO Active Folds (Seed {provenance['descriptive_seed']}):** `{list(fast_folds)}`",
        "",
        "## 1. Standard OOD Benchmark (PR-AUC / TPR@tau* / FPR@tau*)",
        "",
        "| Model | D_val PR-AUC | T_unseen_tamper PR-AUC | T_unseen_domain PR-AUC | "
        "T_double_ood PR-AUC | T_double_ood Recall@1%FPR | T_double_ood TPR@tau* | "
        "T_double_ood FPR@tau* | T_double_ood ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in models:
        std = summary_metrics.get(model_id, {}).get("standard", {})
        is_multi = model_id == "B1_Lexical_Only" and len(b1_seeds) > 1
        s_pr = "pr_auc_std" if is_multi else None
        s_rec = "recall_at_fpr_010_std" if is_multi else None
        s_tpr = "tpr_at_tau_std" if is_multi else None
        s_fpr = "fpr_at_tau_std" if is_multi else None
        s_ece = "ece_std" if is_multi else None
        lines.append(
            f"| `{model_id}` | "
            f"{_fmt_metric(std.get('D_val'), 'pr_auc', std_key=s_pr)} | "
            f"{_fmt_metric(std.get('T_unseen_tamper'), 'pr_auc', std_key=s_pr)} | "
            f"{_fmt_metric(std.get('T_unseen_domain'), 'pr_auc', std_key=s_pr)} | "
            f"{_fmt_metric(std.get('T_double_ood'), 'pr_auc', std_key=s_pr)} | "
            f"{_fmt_metric(std.get('T_double_ood'), 'recall_at_fpr_010', std_key=s_rec)} | "
            f"{_fmt_metric(std.get('T_double_ood'), 'tpr_at_tau', std_key=s_tpr)} | "
            f"{_fmt_metric(std.get('T_double_ood'), 'fpr_at_tau', std_key=s_fpr, as_pct=True)} | "
            f"{_fmt_metric(std.get('T_double_ood'), 'ece', std_key=s_ece)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Hard-Negative False Positive Rate at Frozen D_val tau* (`T_hard_neg`)",
            "",
            "| Model | Overall FPR | H1_xss FPR | H2_http FPR | H3_english FPR |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model_id in models:
        hn = summary_metrics.get(model_id, {}).get("standard", {}).get(HARD_NEG_SPLIT)
        is_multi = model_id == "B1_Lexical_Only" and len(b1_seeds) > 1
        s_ov = "overall_fpr_std" if is_multi else None
        s_h1 = "fpr_H1_xss_std" if is_multi else None
        s_h2 = "fpr_H2_http_std" if is_multi else None
        s_h3 = "fpr_H3_english_std" if is_multi else None
        lines.append(
            f"| `{model_id}` | "
            f"{_fmt_metric(hn, 'overall_fpr', std_key=s_ov, as_pct=True)} | "
            f"{_fmt_metric(hn, 'fpr_H1_xss', std_key=s_h1, as_pct=True)} | "
            f"{_fmt_metric(hn, 'fpr_H2_http', std_key=s_h2, as_pct=True)} | "
            f"{_fmt_metric(hn, 'fpr_H3_english', std_key=s_h3, as_pct=True)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Leave-One-Family-Out (LOFO) Generalization (Seed 42)",
            "",
        ]
    )
    header_cols = ["Model"]
    for fold in fast_folds:
        header_cols.append(f"{fold} PR-AUC")
        header_cols.append(f"{fold} TPR@tau*")
    header_cols.extend(["Mean(F2,F4) PR-AUC", "Mean(F2,F4) TPR@tau*"])
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(header_cols) - 1)) + "|")

    for model_id in models:
        lofo = summary_metrics.get(model_id, {}).get("lofo", {})
        row_cells = [f"`{model_id}`"]
        for fold in fast_folds:
            fm = lofo.get(fold)
            row_cells.append(_fmt_metric(fm, "pr_auc"))
            row_cells.append(_fmt_metric(fm, "tpr_at_tau"))
        f2_pr = _extract_finite_metric(summary_metrics.get(model_id), "lofo", "F2", "pr_auc")
        f4_pr = _extract_finite_metric(summary_metrics.get(model_id), "lofo", "F4", "pr_auc")
        f2_tpr = _extract_finite_metric(summary_metrics.get(model_id), "lofo", "F2", "tpr_at_tau")
        f4_tpr = _extract_finite_metric(summary_metrics.get(model_id), "lofo", "F4", "tpr_at_tau")
        mean_pr = _safe_mean(f2_pr, f4_pr)
        mean_tpr = _safe_mean(f2_tpr, f4_tpr)
        row_cells.append(f"{mean_pr:.4f}" if mean_pr is not None else "n/a")
        row_cells.append(f"{mean_tpr:.4f}" if mean_tpr is not None else "n/a")
        lines.append("| " + " | ".join(row_cells) + " |")

    # Section 4: Lexical branch diagnostics (masked features + top w_sql / w_ben tokens)
    lines.extend(["", "## 4. Lexical Branch Diagnostics (k=30)", ""])
    masked = standard_meta.get("masked_features") or standard_meta.get("scaler", {}).get(
        "masked_features", []
    )
    lines.append(
        f"- **Constant-masked features (`sigma < 1e-6`):** "
        f"`{list(masked) if masked else 'none'}`"
    )
    top_sql, top_ben = _extract_top_tokens(standard_meta)
    if top_sql or top_ben:
        lines.extend(
            [
                "",
                "| Rank | Top `w_sql` Token | `w_sql` | Top `w_ben` Token | `w_ben` |",
                "|---:|---|---:|---|---:|",
            ]
        )
        n_rows = max(len(top_sql), len(top_ben))
        for idx in range(n_rows):
            s_tok, s_wt = top_sql[idx] if idx < len(top_sql) else ("", float("nan"))
            b_tok, b_wt = top_ben[idx] if idx < len(top_ben) else ("", float("nan"))
            s_tok_fmt = f"`{s_tok}`" if s_tok else "-"
            b_tok_fmt = f"`{b_tok}`" if b_tok else "-"
            s_wt_fmt = f"{s_wt:.4f}" if math.isfinite(s_wt) else "-"
            b_wt_fmt = f"{b_wt:.4f}" if math.isfinite(b_wt) else "-"
            lines.append(f"| {idx + 1} | {s_tok_fmt} | {s_wt_fmt} | {b_tok_fmt} | {b_wt_fmt} |")
    else:
        lines.append(
            "- *Top `w_sql` / `w_ben` token weights not reported in lexical cache metadata.*"
        )

    # Section 5: Per-family recall summary on T_double_ood
    lines.extend(
        [
            "",
            "## 5. Per-Tamper-Family Recall@tau* on `T_double_ood`",
            "",
            "Full breakdown saved to `results/stage0_per_tamper.csv`.",
            "",
        ]
    )
    family_rows: dict[str, dict[str, float]] = {}
    family_counts: dict[str, int] = {}
    for model_id in models:
        df_pt = per_tamper_by_model.get(model_id)
        if df_pt is None or df_pt.empty:
            continue
        fam_df = df_pt[df_pt["group_type"] == "tamper_family"]
        for _, row in fam_df.iterrows():
            fam = str(row["group_value"])
            family_rows.setdefault(fam, {})[model_id] = float(row["recall_at_tau"])
            family_counts[fam] = int(row["n_attacks"])

    if family_rows:
        lines.append(
            "| Tamper Family | Attacks | B0b_CharTFIDF_LR | C2_B1_LightGBM | B1_Lexical_Only |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for fam in sorted(family_rows):
            vals = family_rows[fam]
            cells = [
                f"{vals[m]:.4f}" if m in vals and math.isfinite(vals[m]) else "n/a"
                for m in models
            ]
            lines.append(f"| `{fam}` | {family_counts[fam]} | " + " | ".join(cells) + " |")

    # Section 6: Gate 2 Verdict
    r1 = gate_decision["rule1_details"]
    r2 = gate_decision["rule2_details"]
    th = gate_decision["thresholds"]
    lines.extend(
        [
            "",
            "## 6. Gate 2 Pre-Registered Stage-0 Decision Verdict",
            "",
            f"- **Verdict:** **`{gate_decision['verdict']}`**",
            f"- **Recommended Endpoint 1:** `{gate_decision['recommended_endpoint_1']}`",
            f"- **Rule 1 (`promote_lofo_and_hard_neg`):** "
            f"`{gate_decision['promote_lofo_and_hard_neg']}` "
            f"(threshold `>= {th['promote_lofo_pr_auc_thresh']:.3f}`; "
            f"`B0b` tamper={r1['t_unseen_tamper_pr_auc']}, "
            f"domain={r1['t_unseen_domain_pr_auc']}, "
            f"double_ood={r1['t_double_ood_pr_auc']})",
            f"- **Rule 2 (`stop_and_simplify`):** `{gate_decision['stop_and_simplify']}` "
            f"(triggered_by=`{r2['triggered_by']}`; thresholds: "
            f"LOFO F2/F4 PR-AUC `>= {th['stop_lofo_pr_auc_thresh']:.3f}`, "
            f"Hard-Neg FPR `<= {th['stop_hard_neg_fpr_thresh']:.3f}`, "
            f"LOFO F2/F4 TPR@tau* `>= {th['stop_lofo_tpr_thresh']:.2f}`)",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage0_probe(
    cfg: ProjectConfig,
    *,
    seeds: list[int] | None = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Orchestrate the full Step 2 Stage-0 Empirical Difficulty Probe.

    Extracts/caches ``k=30`` OOF lexical features for standard and active LOFO splits,
    runs ``B0b_CharTFIDF_LR``, ``C2_B1_LightGBM``, and ``B1_Lexical_Only`` (3 seeds on
    standard splits, descriptive seed on LOFO), persists per-run predictions and
    ``RunTracker`` metadata, evaluates Gate 2 (Rules 1 & 2), and writes:
    - ``manifests/scaler_stats.json``
    - ``manifests/stage0_decision.json``
    - ``results/stage0_probe.md``
    - ``results/stage0_per_tamper.csv``
    """
    b1_seeds = [int(s) for s in (seeds if seeds else cfg.training["seeds"])]
    desc_seed = int(cfg.training.get("descriptive_seed", 42))
    n_oof_folds = int(cfg.features.get("oof_folds", 5))
    max_lex_bytes = int(cfg.features.get("l_max_lex_bytes", 4096))
    fast_folds = [str(f) for f in cfg.data["lofo"]["fast_folds"]]

    config_hash = compute_config_hash(cfg)
    split_manifest_path = cfg.paths.manifests_dir / "split_manifest.json"
    data_manifest_hash = (
        sha256_file(split_manifest_path) if split_manifest_path.is_file() else ""
    )

    # 1. Load frozen standard splits & extract/cache k=30 OOF lexical features
    std_train_df, std_eval_dfs = _load_standard_splits(cfg.paths.processed_data_dir)
    std_lex_dir = cfg.paths.artifacts_dir / "lexical" / "standard"
    X_std_train, X_std_eval, std_lex_meta = _get_or_extract_lexical(
        std_train_df,
        std_eval_dfs,
        std_lex_dir,
        n_folds=n_oof_folds,
        seed=desc_seed,
        max_lex_bytes=max_lex_bytes,
        force_recompute=force_recompute,
    )

    scaler_stats_path = cfg.paths.manifests_dir / "scaler_stats.json"
    scaler_payload: dict[str, Any] = {
        "spec_version": SPEC_VERSION,
        "generated_at": utc_now_iso(),
        "config_hash": config_hash,
        "data_manifest_hash": data_manifest_hash,
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": EXPECTED_FEATURE_DIM,
        "split": "standard",
        "oof_folds": n_oof_folds,
        "seed": desc_seed,
        "lexical_meta": std_lex_meta,
    }
    atomic_write_json(scaler_stats_path, scaler_payload)
    lexical_manifest_hash = sha256_file(scaler_stats_path)

    def _make_tracker(protocol: str, model_id: str, seed: int) -> RunTracker:
        return RunTracker(
            cfg.paths.runs_dir,
            make_run_id(protocol, model_id, seed),
            registry_path=cfg.paths.registry_path,
            config_hash=config_hash,
            data_manifest_hash=data_manifest_hash,
            lexical_manifest_hash=lexical_manifest_hash,
            repo_root=cfg.paths.repo_root,
        )

    y_std_train = std_train_df["label"].to_numpy(dtype=np.int64)
    y_std_val = std_eval_dfs["D_val"]["label"].to_numpy(dtype=np.int64)

    summary_metrics: dict[str, dict[str, Any]] = {
        "B0b_CharTFIDF_LR": {"standard": {}, "lofo": {}},
        "C2_B1_LightGBM": {"standard": {}, "lofo": {}},
        "B1_Lexical_Only": {"standard": {}, "standard_per_seed": {}, "lofo": {}},
    }
    per_tamper_by_model: dict[str, pd.DataFrame] = {}

    # 2. Standard splits: B0b_CharTFIDF_LR (seed 42)
    b0b_tracker = _make_tracker("std", "B0b_CharTFIDF_LR", desc_seed)
    b0b_tracker.mark_running({"stage": "stage0", "protocol": "std", "seed": desc_seed})
    try:
        b0b_out = run_char_tfidf_logreg(
            std_train_df["x_norm"].astype(str).tolist(),
            y_std_train,
            {
                name: (df["x_norm"].astype(str).tolist(), df["label"].to_numpy(dtype=np.int64))
                for name, df in std_eval_dfs.items()
            },
            cfg=cfg,
            seed=desc_seed,
        )
        b0b_res = _evaluate_and_save_run(
            tracker=b0b_tracker,
            eval_dfs=std_eval_dfs,
            logits_by_split=b0b_out["logits"],
            eval_cfg=cfg.evaluation,
            seed=desc_seed,
            extra_meta={"vocab_size": b0b_out["vocab_size"], "n_train": b0b_out["n_train"]},
        )
    except Exception as exc:
        b0b_tracker.mark_failed(str(exc))
        raise
    summary_metrics["B0b_CharTFIDF_LR"]["standard"] = b0b_res["metrics"]
    if b0b_res["per_tamper"] is not None:
        per_tamper_by_model["B0b_CharTFIDF_LR"] = b0b_res["per_tamper"]

    # 3. Standard splits: C2_B1_LightGBM (seed 42)
    c2_tracker = _make_tracker("std", "C2_B1_LightGBM", desc_seed)
    c2_tracker.mark_running({"stage": "stage0", "protocol": "std", "seed": desc_seed})
    try:
        c2_out = train_lightgbm_control(
            X_std_train,
            y_std_train,
            {
                name: (X_std_eval[name], df["label"].to_numpy(dtype=np.int64))
                for name, df in std_eval_dfs.items()
            },
            seed=desc_seed,
            cfg=cfg,
        )
        c2_res = _evaluate_and_save_run(
            tracker=c2_tracker,
            eval_dfs=std_eval_dfs,
            logits_by_split=c2_out["logits"],
            eval_cfg=cfg.evaluation,
            seed=desc_seed,
            extra_meta={
                "feature_importances": c2_out["feature_importances"],
                "n_train": c2_out["n_train"],
            },
        )
    except Exception as exc:
        c2_tracker.mark_failed(str(exc))
        raise
    summary_metrics["C2_B1_LightGBM"]["standard"] = c2_res["metrics"]
    if c2_res["per_tamper"] is not None:
        per_tamper_by_model["C2_B1_LightGBM"] = c2_res["per_tamper"]

    # 4. Standard splits: B1_Lexical_Only (all seeds in b1_seeds)
    b1_seed_results: list[dict[str, Any]] = []
    b1_desc_seed = desc_seed if desc_seed in b1_seeds else b1_seeds[0]
    for seed in b1_seeds:
        b1_tracker = _make_tracker("std", "B1_Lexical_Only", seed)
        b1_tracker.mark_running({"stage": "stage0", "protocol": "std", "seed": seed})
        try:
            b1_out = train_b1_lexical_mlp(
                X_std_train,
                y_std_train,
                X_std_eval,
                y_std_val,
                seed=seed,
                cfg=cfg,
            )
            b1_res = _evaluate_and_save_run(
                tracker=b1_tracker,
                eval_dfs=std_eval_dfs,
                logits_by_split=b1_out["logits"],
                eval_cfg=cfg.evaluation,
                seed=seed,
                extra_meta={
                    "best_epoch": b1_out["best_epoch"],
                    "best_val_pr_auc": b1_out["best_val_pr_auc"],
                    "param_count": b1_out["param_count"],
                },
            )
        except Exception as exc:
            b1_tracker.mark_failed(str(exc))
            raise
        b1_seed_results.append(b1_res)
        summary_metrics["B1_Lexical_Only"]["standard_per_seed"][str(seed)] = b1_res["metrics"]
        if seed == b1_desc_seed and b1_res["per_tamper"] is not None:
            per_tamper_by_model["B1_Lexical_Only"] = b1_res["per_tamper"]

    summary_metrics["B1_Lexical_Only"]["standard"] = _aggregate_seed_runs(b1_seed_results)

    # 5. Active LOFO folds (F1, F2, F4) — seed 42 for all 3 models
    for fold in fast_folds:
        protocol = f"lofo_{fold}"
        fold_train_df, fold_eval_dfs = _load_lofo_splits(cfg.paths.processed_data_dir, fold)
        fold_lex_dir = cfg.paths.artifacts_dir / "lexical" / f"lofo_{fold}"
        X_f_train, X_f_eval, _ = _get_or_extract_lexical(
            fold_train_df,
            fold_eval_dfs,
            fold_lex_dir,
            n_folds=n_oof_folds,
            seed=desc_seed,
            max_lex_bytes=max_lex_bytes,
            force_recompute=force_recompute,
        )
        y_f_train = fold_train_df["label"].to_numpy(dtype=np.int64)
        y_f_val = fold_eval_dfs["D_val"]["label"].to_numpy(dtype=np.int64)

        # B0b on LOFO fold
        tr_b0b = _make_tracker(protocol, "B0b_CharTFIDF_LR", desc_seed)
        tr_b0b.mark_running({"stage": "stage0", "protocol": protocol, "seed": desc_seed})
        try:
            out_b0b = run_char_tfidf_logreg(
                fold_train_df["x_norm"].astype(str).tolist(),
                y_f_train,
                {
                    name: (df["x_norm"].astype(str).tolist(), df["label"].to_numpy(dtype=np.int64))
                    for name, df in fold_eval_dfs.items()
                },
                cfg=cfg,
                seed=desc_seed,
            )
            res_b0b = _evaluate_and_save_run(
                tracker=tr_b0b,
                eval_dfs=fold_eval_dfs,
                logits_by_split=out_b0b["logits"],
                eval_cfg=cfg.evaluation,
                seed=desc_seed,
                extra_meta={"fold": fold, "vocab_size": out_b0b["vocab_size"]},
            )
        except Exception as exc:
            tr_b0b.mark_failed(str(exc))
            raise
        summary_metrics["B0b_CharTFIDF_LR"]["lofo"][fold] = res_b0b["metrics"]["T_lofo"]

        # C2 LightGBM on LOFO fold
        tr_c2 = _make_tracker(protocol, "C2_B1_LightGBM", desc_seed)
        tr_c2.mark_running({"stage": "stage0", "protocol": protocol, "seed": desc_seed})
        try:
            out_c2 = train_lightgbm_control(
                X_f_train,
                y_f_train,
                {
                    name: (X_f_eval[name], df["label"].to_numpy(dtype=np.int64))
                    for name, df in fold_eval_dfs.items()
                },
                seed=desc_seed,
                cfg=cfg,
            )
            res_c2 = _evaluate_and_save_run(
                tracker=tr_c2,
                eval_dfs=fold_eval_dfs,
                logits_by_split=out_c2["logits"],
                eval_cfg=cfg.evaluation,
                seed=desc_seed,
                extra_meta={"fold": fold},
            )
        except Exception as exc:
            tr_c2.mark_failed(str(exc))
            raise
        summary_metrics["C2_B1_LightGBM"]["lofo"][fold] = res_c2["metrics"]["T_lofo"]

        # B1 Lexical MLP on LOFO fold
        tr_b1 = _make_tracker(protocol, "B1_Lexical_Only", desc_seed)
        tr_b1.mark_running({"stage": "stage0", "protocol": protocol, "seed": desc_seed})
        try:
            out_b1 = train_b1_lexical_mlp(
                X_f_train,
                y_f_train,
                X_f_eval,
                y_f_val,
                seed=desc_seed,
                cfg=cfg,
            )
            res_b1 = _evaluate_and_save_run(
                tracker=tr_b1,
                eval_dfs=fold_eval_dfs,
                logits_by_split=out_b1["logits"],
                eval_cfg=cfg.evaluation,
                seed=desc_seed,
                extra_meta={
                    "fold": fold,
                    "best_epoch": out_b1["best_epoch"],
                    "best_val_pr_auc": out_b1["best_val_pr_auc"],
                    "param_count": out_b1["param_count"],
                },
            )
        except Exception as exc:
            tr_b1.mark_failed(str(exc))
            raise
        summary_metrics["B1_Lexical_Only"]["lofo"][fold] = res_b1["metrics"]["T_lofo"]

    # 6. Evaluate Gate 2 & write manifests/results
    gate_decision = evaluate_stage0_gate(summary_metrics, cfg.evaluation)
    provenance = {
        "generated_at": utc_now_iso(),
        "spec_version": SPEC_VERSION,
        "config_hash": config_hash,
        "data_manifest_hash": data_manifest_hash,
        "lexical_manifest_hash": lexical_manifest_hash,
        "b1_seeds": b1_seeds,
        "descriptive_seed": desc_seed,
        "fast_folds": fast_folds,
    }

    decision_path = cfg.paths.manifests_dir / "stage0_decision.json"
    atomic_write_json(
        decision_path,
        {
            "provenance": provenance,
            "gate_decision": gate_decision,
            "summary_metrics": summary_metrics,
        },
    )

    per_tamper_csv_path = cfg.paths.results_dir / "stage0_per_tamper.csv"
    _write_per_tamper_csv(per_tamper_csv_path, per_tamper_by_model)

    report_md_path = cfg.paths.results_dir / "stage0_probe.md"
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md = _render_stage0_markdown(
        summary_metrics=summary_metrics,
        gate_decision=gate_decision,
        standard_meta=std_lex_meta,
        per_tamper_by_model=per_tamper_by_model,
        fast_folds=fast_folds,
        b1_seeds=b1_seeds,
        provenance=provenance,
    )
    report_md_path.write_text(report_md, encoding="utf-8", newline="\n")

    return {
        "provenance": provenance,
        "summary_metrics": summary_metrics,
        "gate_decision": gate_decision,
        "outputs": {
            "scaler_stats_json": str(scaler_stats_path),
            "stage0_decision_json": str(decision_path),
            "stage0_probe_md": str(report_md_path),
            "stage0_per_tamper_csv": str(per_tamper_csv_path),
        },
    }


__all__ = [
    "evaluate_stage0_gate",
    "run_stage0_probe",
    "train_b1_lexical_mlp",
]
