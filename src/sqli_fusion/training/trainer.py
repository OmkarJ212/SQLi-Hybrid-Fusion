"""Resumable mixed-precision trainer with half-epoch PR-AUC early stopping (Step 3-4)."""

from __future__ import annotations

import contextlib
import functools
import gc
import math
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from sqli_fusion.config import compute_config_hash
from sqli_fusion.data.dataset import SQLiFusionDataset, dynamic_collate_fn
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
from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM
from sqli_fusion.models.external import run_nitvob_baseline, train_lightgbm_control
from sqli_fusion.models.registry import build_model, count_new_params, load_model_specs
from sqli_fusion.provenance import RunTracker, make_run_id, sha256_file
from sqli_fusion.training.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint_atomic,
)
from sqli_fusion.training.losses import compute_hybrid_loss
from sqli_fusion.training.optim import build_optimizer_and_scheduler
from sqli_fusion.training.probe_runner import train_b1_lexical_mlp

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

SUITE_MODELS: dict[str, list[str]] = {
    "primary": ["B2_BERT_Retrained", "H1_Symmetric_Concat", "H2_Gated_Hybrid"],
    "descriptive": ["A1_GateOnly", "A2_Gate_ModDrop", "A3_Gate_ModDrop_Aux", "C4_BERT_Raw"],
    "stage0": ["B0_Nitvob_OffShelf", "B0b_CharTFIDF_LR", "B1_Lexical_Only", "C2_B1_LightGBM"],
    "control": ["C1_B0_on_x_norm", "C2_B1_LightGBM", "C3_LateFusion_Stack", "C4_BERT_Raw"],
    "external": ["B0_Nitvob_OffShelf", "C1_B0_on_x_norm"],
}

NITVOB_ALIASES: frozenset[str] = frozenset(
    {"B0_Nitvob_OffShelf", "B0_Nitvob_Repro", "C1_B0_on_x_norm"}
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, target)


def _load_protocol_splits(
    cfg: ProjectConfig,
    protocol: str,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], Path, str]:
    """Load frozen Parquet splits and lexical cache path for ``std`` or ``lofo_<fold>``."""
    processed_dir = cfg.paths.processed_data_dir
    manifests_dir = cfg.paths.manifests_dir

    if protocol == "std":
        split_dir = processed_dir / "standard"
        train_path = split_dir / "D_train.parquet"
        if not train_path.is_file():
            raise FileNotFoundError(
                f"Missing frozen standard split {train_path}. Run `sqli-fusion audit` first."
            )
        train_df = pd.read_parquet(train_path)
        eval_dfs: dict[str, pd.DataFrame] = {}
        for split_name in STANDARD_EVAL_SPLITS:
            path = split_dir / f"{split_name}.parquet"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing frozen standard split {path}. Run `sqli-fusion audit` first."
                )
            eval_dfs[split_name] = pd.read_parquet(path)
        hn_path = split_dir / f"{HARD_NEG_SPLIT}.parquet"
        if hn_path.is_file():
            hn_df = pd.read_parquet(hn_path)
            if len(hn_df) > 0:
                eval_dfs[HARD_NEG_SPLIT] = hn_df
        lex_cache_dir = cfg.paths.artifacts_dir / "lexical" / "standard"
        data_manifest = manifests_dir / "split_manifest.json"
        data_manifest_hash = sha256_file(data_manifest) if data_manifest.is_file() else ""
        return train_df, eval_dfs, lex_cache_dir, data_manifest_hash

    if protocol.startswith("lofo_"):
        fold = protocol.split("lofo_", 1)[1]
        split_dir = processed_dir / "lofo" / fold
        train_path = split_dir / "D_train.parquet"
        if not train_path.is_file():
            raise FileNotFoundError(
                f"Missing frozen LOFO split {train_path}. Run `sqli-fusion audit` first."
            )
        train_df = pd.read_parquet(train_path)
        eval_dfs = {}
        for split_name in LOFO_EVAL_SPLITS:
            path = split_dir / f"{split_name}.parquet"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing frozen LOFO split {path}. Run `sqli-fusion audit` first."
                )
            eval_dfs[split_name] = pd.read_parquet(path)
        lex_cache_dir = cfg.paths.artifacts_dir / "lexical" / f"lofo_{fold}"
        split_manifest = manifests_dir / "split_manifest.json"
        lofo_manifest_name = str(
            cfg.data.get("lofo", {}).get("manifest_filename", "lofo_manifest.json")
        )
        lofo_manifest = manifests_dir / lofo_manifest_name
        # Match probe_runner.py: anchor data_manifest_hash to split_manifest.json when present
        # so cross-protocol eval_runner provenance checks stay consistent across std + lofo_F*.
        if split_manifest.is_file():
            data_manifest_hash = sha256_file(split_manifest)
        elif lofo_manifest.is_file():
            data_manifest_hash = sha256_file(lofo_manifest)
        else:
            data_manifest_hash = ""
        return train_df, eval_dfs, lex_cache_dir, data_manifest_hash

    raise ValueError(
        f"Unsupported protocol {protocol!r}. Expected 'std' or 'lofo_<fold>'."
    )


def _resolve_lexical_manifest_hash(cfg: ProjectConfig, lex_cache_dir: Path) -> str:
    """Resolve SHA-256 hash of lexical scaler manifest (matching probe_runner.py)."""
    scaler_stats = cfg.paths.manifests_dir / "scaler_stats.json"
    if scaler_stats.is_file():
        return sha256_file(scaler_stats)
    cache_manifest = lex_cache_dir / "lexical_manifest.json"
    if cache_manifest.is_file():
        return sha256_file(cache_manifest)
    cache_stats = lex_cache_dir / "scaler_stats.json"
    if cache_stats.is_file():
        return sha256_file(cache_stats)
    return ""


def _ensure_lexical_features(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    eval_dfs: Mapping[str, pd.DataFrame],
    lex_cache_dir: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], str]:
    """Load cached k=30 lexical features or extract and cache them automatically."""
    expected_splits = set(eval_dfs.keys())
    if lex_cache_dir.is_dir():
        try:
            cached_train, cached_eval, _ = load_lexical_cache(lex_cache_dir)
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
                    _resolve_lexical_manifest_hash(cfg, lex_cache_dir),
                )
        except (FileNotFoundError, KeyError, ValueError):
            pass

    n_folds = int(cfg.features.get("oof_folds", 5))
    split_seed = int(cfg.data.get("split_seed", 42))
    max_lex_bytes = int(cfg.features.get("l_max_lex_bytes", 4096))

    X_train, X_eval, meta = extract_oof_lexical_features(
        train_df,
        dict(eval_dfs),
        n_folds=n_folds,
        seed=split_seed,
        max_lex_bytes=max_lex_bytes,
    )
    save_lexical_cache(lex_cache_dir, X_train, X_eval, meta)
    return (
        np.asarray(X_train, dtype=np.float32),
        {k: np.asarray(v, dtype=np.float32) for k, v in X_eval.items()},
        _resolve_lexical_manifest_hash(cfg, lex_cache_dir),
    )


def _forward_model(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    device: torch.device,
    needs_lex: bool,
) -> dict[str, Any]:
    input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
    attention_mask = batch["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
    if needs_lex:
        lex_feats = batch["lex_feats"].to(device, non_blocking=(device.type == "cuda"))
        raw_out = model(input_ids=input_ids, attention_mask=attention_mask, lex_feats=lex_feats)
    else:
        raw_out = model(input_ids=input_ids, attention_mask=attention_mask)
    if isinstance(raw_out, torch.Tensor):
        return {"logits": raw_out}
    return dict(raw_out)


@torch.no_grad()
def _predict_split(
    model: nn.Module,
    df: pd.DataFrame,
    *,
    input_col: str,
    tokenizer: Any,
    lex_feats: np.ndarray | None,
    needs_lex: bool,
    batch_size: int,
    max_tokens: int,
    pad_token_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run batched ``@torch.no_grad()`` inference returning ``(logits, gate_mean | None)``."""
    model.eval()
    ds = SQLiFusionDataset(
        df[input_col].astype(str).tolist(),
        tokenizer,
        lex_feats=lex_feats if needs_lex else None,
        labels=None,
        max_tokens=max_tokens,
    )
    collate = functools.partial(
        dynamic_collate_fn,
        pad_token_id=pad_token_id,
        max_tokens=max_tokens,
    )
    loader = DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        drop_last=False,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
    )

    logit_chunks: list[np.ndarray] = []
    gate_chunks: list[np.ndarray] = []
    has_gates = False

    for batch in loader:
        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            out = _forward_model(model, batch, device=device, needs_lex=needs_lex)

        logits_t = out["logits"].detach().float().reshape(-1).cpu().numpy()
        logit_chunks.append(logits_t)
        g_mean = out.get("gate_mean")
        if g_mean is not None:
            has_gates = True
            gate_chunks.append(g_mean.detach().float().reshape(-1).cpu().numpy())

    logits_all = (
        np.concatenate(logit_chunks, axis=0).astype(np.float32, copy=False)
        if logit_chunks
        else np.zeros((0,), dtype=np.float32)
    )
    if not np.all(np.isfinite(logits_all)):
        raise FloatingPointError("Non-finite logits produced during evaluation.")

    gates_all: np.ndarray | None = None
    if has_gates:
        gates_all = np.concatenate(gate_chunks, axis=0).astype(np.float32, copy=False)
        if not np.all(np.isfinite(gates_all)):
            raise FloatingPointError("Non-finite gate_mean values produced during evaluation.")
    return logits_all, gates_all


def _write_predictions_and_complete(
    *,
    tracker: RunTracker,
    eval_dfs: Mapping[str, pd.DataFrame],
    logits_by_split: Mapping[str, np.ndarray],
    gates_by_split: Mapping[str, np.ndarray | None] | None,
    eval_cfg: Mapping[str, Any],
    seed: int,
    extra_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute frozen D_val tau*/Platt, write Parquet predictions, and mark COMPLETED."""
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

    preds_dir = tracker.run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    split_metrics: dict[str, dict[str, float]] = {}
    pred_dfs: dict[str, pd.DataFrame] = {}

    for split_name, df in eval_dfs.items():
        z = np.asarray(logits_by_split[split_name], dtype=np.float32).reshape(-1)
        if z.size != len(df):
            raise ValueError(
                f"Logit count ({z.size}) != DataFrame length ({len(df)}) for split {split_name}"
            )
        keep_cols = [c for c in PRED_META_COLUMNS if c in df.columns]
        out_df = df[keep_cols].reset_index(drop=True).copy()
        out_df["logit"] = z
        out_df["prob_cal"] = apply_platt(
            z, float(platt["a"]), float(platt["b"])
        ).astype(np.float32)
        out_df["pred_at_tau"] = (z > float(tau_star)).astype(np.int8)

        g_arr = gates_by_split.get(split_name) if gates_by_split is not None else None
        if g_arr is not None:
            g_vec = np.asarray(g_arr, dtype=np.float32).reshape(-1)
            if g_vec.size != len(df):
                raise ValueError(
                    f"gate_mean count ({g_vec.size}) != DataFrame length ({len(df)}) "
                    f"for split {split_name}"
                )
            out_df["gate_mean"] = g_vec

        _atomic_write_parquet(out_df, preds_dir / f"{split_name}.parquet")
        pred_dfs[split_name] = out_df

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

    if "T_double_ood" in pred_dfs:
        compute_per_tamper_breakdown(
            pred_dfs["T_double_ood"],
            tau_star=tau_star,
            fpr_target=val_fpr_target,
        )

    extra_payload: dict[str, Any] = {
        "tau_star": float(tau_star),
        "val_fpr_target": val_fpr_target,
        "platt": platt,
    }
    extra_payload.update(extra_meta)

    return tracker.mark_completed(metrics=split_metrics, extra=extra_payload)


def _compute_pr_auc(y_true: np.ndarray, logits: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, logits))


def train_single_run(
    *,
    protocol: str,
    model_id: str,
    seed: int,
    cfg: ProjectConfig,
    resume: bool = False,
    device: str | torch.device | None = None,
    max_steps: int | None = None,
    bert_model: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Train a single deterministic ``run_id`` and persist checkpoints, logits, gates, and status.

    Supports atomic crash-resume via ``last_state.pt``, best-checkpoint selection by
    half-epoch ``D_val`` PR-AUC with patience, mixed precision (``bf16`` / ``fp16`` +
    ``GradScaler`` / ``fp32``), NaN/Inf loss guard, and optional ``max_steps`` cap.
    """
    seed_int = int(seed)
    canonical_model_id = (
        "B0_Nitvob_OffShelf" if model_id == "B0_Nitvob_Repro" else str(model_id)
    )
    specs = load_model_specs(cfg)
    if canonical_model_id not in specs:
        raise KeyError(
            f"Unknown model_id {model_id!r}. Valid IDs: {sorted(specs)}"
        )
    spec = specs[canonical_model_id]

    if spec.family == "external":
        out = run_nitvob_baseline(
            cfg,
            device=device,
            bert_model=bert_model,
            tokenizer=tokenizer,
            seed=seed_int,
            resume=resume,
        )
        return dict(out[canonical_model_id])

    run_id = make_run_id(protocol, canonical_model_id, seed_int)
    config_hash = compute_config_hash(cfg)

    train_df, eval_dfs, lex_cache_dir, data_manifest_hash = _load_protocol_splits(
        cfg, protocol
    )
    lexical_manifest_hash = _resolve_lexical_manifest_hash(cfg, lex_cache_dir)

    tracker = RunTracker(
        cfg.paths.runs_dir,
        run_id,
        registry_path=cfg.paths.registry_path,
        config_hash=config_hash,
        data_manifest_hash=data_manifest_hash,
        lexical_manifest_hash=lexical_manifest_hash,
        repo_root=cfg.paths.repo_root,
    )

    if resume and tracker.is_completed():
        existing = tracker.read_status()
        if existing is not None:
            return existing
        return {"run_id": run_id, "state": "COMPLETED", "skipped": True}

    needs_lex = spec.family in {"lexical_mlp", "hybrid", "lightgbm"}
    X_train: np.ndarray | None = None
    X_eval: dict[str, np.ndarray] | None = None
    if needs_lex:
        X_train, X_eval, lexical_manifest_hash = _ensure_lexical_features(
            cfg, train_df, eval_dfs, lex_cache_dir
        )
        tracker.lexical_manifest_hash = lexical_manifest_hash

    # Clean delegation for B1_Lexical_Only
    if canonical_model_id == "B1_Lexical_Only" or spec.family == "lexical_mlp":
        assert X_train is not None and X_eval is not None
        tracker.mark_running(
            {
                "model_id": canonical_model_id,
                "protocol": protocol,
                "seed": seed_int,
                "input_view": spec.input_view,
            }
        )
        try:
            dev_str = (
                str(device)
                if device is not None
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            b1_out = train_b1_lexical_mlp(
                X_train,
                train_df["label"].to_numpy(dtype=np.int64),
                X_eval,
                eval_dfs["D_val"]["label"].to_numpy(dtype=np.int64),
                seed=seed_int,
                cfg=cfg,
                device=dev_str,
            )
            return _write_predictions_and_complete(
                tracker=tracker,
                eval_dfs=eval_dfs,
                logits_by_split=b1_out["logits"],
                gates_by_split=None,
                eval_cfg=cfg.evaluation,
                seed=seed_int,
                extra_meta={
                    "model_id": canonical_model_id,
                    "protocol": protocol,
                    "seed": seed_int,
                    "input_view": spec.input_view,
                    "best_epoch": b1_out["best_epoch"],
                    "best_val_pr_auc": b1_out["best_val_pr_auc"],
                    "trainable_params": b1_out["param_count"],
                    "peak_vram_mb": 0.0,
                },
            )
        except Exception as exc:
            tracker.mark_failed(str(exc), extra={"model_id": canonical_model_id})
            raise

    # Clean delegation for C2_B1_LightGBM
    if spec.family == "lightgbm":
        assert X_train is not None and X_eval is not None
        tracker.mark_running(
            {
                "model_id": canonical_model_id,
                "protocol": protocol,
                "seed": seed_int,
                "input_view": spec.input_view,
            }
        )
        try:
            lgb_out = train_lightgbm_control(
                X_train,
                train_df["label"].to_numpy(dtype=np.int64),
                X_eval,
                seed=seed_int,
                cfg=cfg,
            )
            return _write_predictions_and_complete(
                tracker=tracker,
                eval_dfs=eval_dfs,
                logits_by_split=lgb_out["logits"],
                gates_by_split=None,
                eval_cfg=cfg.evaluation,
                seed=seed_int,
                extra_meta={
                    "model_id": canonical_model_id,
                    "protocol": protocol,
                    "seed": seed_int,
                    "input_view": spec.input_view,
                    "peak_vram_mb": 0.0,
                },
            )
        except Exception as exc:
            tracker.mark_failed(str(exc), extra={"model_id": canonical_model_id})
            raise

    if spec.family not in {"bert", "hybrid"}:
        raise ValueError(
            f"train_single_run does not train model family {spec.family!r} "
            f"(model_id={canonical_model_id!r})."
        )

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    _seed_everything(seed_int)

    input_col = spec.input_view
    if input_col not in train_df.columns:
        raise KeyError(
            f"Required input column {input_col!r} for {canonical_model_id} missing "
            f"from training split columns {list(train_df.columns)}"
        )

    t_cfg = cfg.training["transformer"]
    h_cfg = cfg.training.get("hybrid_defaults", {})
    loss_cfg = cfg.training.get("loss", {})

    epochs = int(t_cfg.get("epochs", 4))
    batch_size_phys = int(t_cfg.get("batch_size_phys", 32))
    grad_accum_steps = max(1, int(t_cfg.get("grad_accum_steps", 2)))
    grad_clip = float(t_cfg.get("grad_clip", 1.0))
    val_interval_epochs = float(t_cfg.get("val_interval_epochs", 0.5))
    early_stop_patience = int(t_cfg.get("early_stop_patience", 4))
    pos_weight = float(loss_cfg.get("pos_weight", 2.0))
    lambda_bert = float(h_cfg.get("lambda_bert", 0.20)) if spec.use_aux_heads else 0.0
    lambda_lex = float(h_cfg.get("lambda_lex", 0.30)) if spec.use_aux_heads else 0.0
    lambda_gate = float(spec.lambda_gate)
    max_tokens = int(cfg.features.get("l_max_tokens", 192))
    backbone_name = str(t_cfg.get("backbone", "bert-base-uncased"))

    last_state_path = tracker.run_dir / "last_state.pt"
    best_model_path = tracker.run_dir / "best_model.pt"

    tracker.mark_running(
        {
            "model_id": canonical_model_id,
            "protocol": protocol,
            "seed": seed_int,
            "input_view": input_col,
            "device": str(dev),
            "resumed": bool(resume and last_state_path.is_file()),
        }
    )

    model: nn.Module | None = None
    optimizer: Any | None = None
    scheduler: Any | None = None
    scaler: Any | None = None
    global_step = 0
    last_epoch_seen = 0
    last_step_in_epoch_seen = 0
    save_last_fn: Any | None = None

    try:
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        raw_pad_id = getattr(tokenizer, "pad_token_id", None)
        pad_token_id = 0 if raw_pad_id is None else int(raw_pad_id)

        train_ds = SQLiFusionDataset(
            train_df[input_col].astype(str).tolist(),
            tokenizer,
            lex_feats=X_train if needs_lex else None,
            labels=train_df["label"].to_numpy(dtype=np.float32),
            max_tokens=max_tokens,
        )
        collate = functools.partial(
            dynamic_collate_fn,
            pad_token_id=pad_token_id,
            max_tokens=max_tokens,
        )

        drop_last = bool(t_cfg.get("drop_last", True)) and (len(train_df) >= batch_size_phys)
        micro_per_epoch = (
            len(train_df) // batch_size_phys
            if drop_last
            else math.ceil(len(train_df) / max(1, batch_size_phys))
        )
        if micro_per_epoch <= 0:
            raise ValueError(f"Training split is empty for {run_id}.")

        if micro_per_epoch >= grad_accum_steps:
            effective_accum = grad_accum_steps
            steps_per_epoch = micro_per_epoch // grad_accum_steps
            usable_micro_per_epoch = steps_per_epoch * grad_accum_steps
        else:
            effective_accum = micro_per_epoch
            steps_per_epoch = 1
            usable_micro_per_epoch = micro_per_epoch

        total_steps = max(1, epochs * steps_per_epoch)
        val_interval_steps = max(1, int(round(val_interval_epochs * steps_per_epoch)))

        model = build_model(canonical_model_id, cfg, bert_model=bert_model).to(dev)
        new_params_count = count_new_params(model)
        optimizer, scheduler = build_optimizer_and_scheduler(
            model, cfg, total_steps=total_steps
        )

        use_amp = False
        amp_dtype = torch.float32
        scaler: Any | None = None
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            if torch.cuda.is_bf16_supported():
                use_amp = True
                amp_dtype = torch.bfloat16
            else:
                use_amp = True
                amp_dtype = torch.float16
                scaler = torch.amp.GradScaler("cuda")

        global_step = 0
        start_epoch = 0
        resume_step_in_epoch = 0
        best_val_pr_auc = -1.0
        best_step = 0
        patience_counter = 0
        val_history: list[dict[str, Any]] = []

        if resume and last_state_path.is_file():
            ckpt = load_checkpoint(last_state_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if scaler is not None and ckpt.get("scaler_state_dict") is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            global_step = int(ckpt.get("global_step", 0))
            start_epoch = int(ckpt.get("epoch", 0))
            resume_step_in_epoch = int(ckpt.get("step_in_epoch", 0))
            best_val_pr_auc = float(ckpt.get("best_val_pr_auc", -1.0))
            best_step = int(ckpt.get("best_step", 0))
            patience_counter = int(ckpt.get("patience_counter", 0))
            val_history = list(ckpt.get("val_history", []))
            if resume_step_in_epoch >= steps_per_epoch:
                start_epoch += 1
                resume_step_in_epoch = 0
            if ckpt.get("rng_state") is not None:
                restore_rng_state(ckpt["rng_state"])

        def _save_last(cur_epoch: int, cur_step_in_epoch: int) -> None:
            assert model is not None and optimizer is not None and scheduler is not None
            state = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "global_step": int(global_step),
                "epoch": int(cur_epoch),
                "step_in_epoch": int(cur_step_in_epoch),
                "best_val_pr_auc": float(best_val_pr_auc),
                "best_step": int(best_step),
                "patience_counter": int(patience_counter),
                "val_history": list(val_history),
                "rng_state": capture_rng_state(),
                "model_id": canonical_model_id,
                "protocol": protocol,
                "seed": seed_int,
                "total_steps": int(total_steps),
            }
            save_checkpoint_atomic(last_state_path, state)

        save_last_fn = _save_last

        def _save_best() -> None:
            best_payload = {
                "model_state_dict": model.state_dict(),
                "global_step": int(global_step),
                "best_val_pr_auc": float(best_val_pr_auc),
                "model_id": canonical_model_id,
                "protocol": protocol,
                "seed": seed_int,
            }
            save_checkpoint_atomic(best_model_path, best_payload)

        val_df = eval_dfs["D_val"]
        val_y = val_df["label"].to_numpy(dtype=np.int64)
        val_lex = X_eval["D_val"] if (needs_lex and X_eval is not None) else None

        def _run_validation(cur_epoch: int, cur_step_in_epoch: int) -> bool:
            nonlocal best_val_pr_auc, best_step, patience_counter
            val_logits, _ = _predict_split(
                model,
                val_df,
                input_col=input_col,
                tokenizer=tokenizer,
                lex_feats=val_lex,
                needs_lex=needs_lex,
                batch_size=batch_size_phys * 2,
                max_tokens=max_tokens,
                pad_token_id=pad_token_id,
                device=dev,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            val_pr_auc = _compute_pr_auc(val_y, val_logits)
            score_cmp = val_pr_auc if math.isfinite(val_pr_auc) else -1.0
            improved = score_cmp > best_val_pr_auc
            if improved or not best_model_path.is_file():
                if improved:
                    best_val_pr_auc = score_cmp
                    best_step = global_step
                    patience_counter = 0
                else:
                    patience_counter += 1
                _save_best()
            else:
                patience_counter += 1

            val_history.append(
                {
                    "global_step": int(global_step),
                    "epoch": int(cur_epoch),
                    "val_pr_auc": float(val_pr_auc),
                    "best_val_pr_auc": float(best_val_pr_auc),
                    "patience_counter": int(patience_counter),
                }
            )
            _save_last(cur_epoch, cur_step_in_epoch)
            model.train()
            return patience_counter >= early_stop_patience

        stopped_early_patience = patience_counter >= early_stop_patience
        stopped_for_max_steps = False
        last_epoch_seen = start_epoch
        last_step_in_epoch_seen = resume_step_in_epoch

        for epoch in range(start_epoch, epochs):
            if stopped_early_patience or stopped_for_max_steps:
                break
            if max_steps is not None and global_step >= int(max_steps):
                if global_step < total_steps:
                    stopped_for_max_steps = True
                break

            loader_gen = torch.Generator()
            loader_gen.manual_seed(seed_int + epoch * 10007)
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size_phys,
                shuffle=True,
                drop_last=drop_last,
                collate_fn=collate,
                generator=loader_gen,
                pin_memory=(dev.type == "cuda"),
            )

            skip_micro = (
                resume_step_in_epoch * effective_accum if epoch == start_epoch else 0
            )
            step_in_epoch = resume_step_in_epoch if epoch == start_epoch else 0
            accum_count = 0
            optimizer.zero_grad(set_to_none=True)
            model.train()

            for micro_idx, batch in enumerate(train_loader):
                if micro_idx >= usable_micro_per_epoch:
                    break
                if micro_idx < skip_micro:
                    continue

                labels_t = batch["labels"].to(dev, non_blocking=(dev.type == "cuda"))
                amp_ctx = (
                    torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    out = _forward_model(model, batch, device=dev, needs_lex=needs_lex)
                    loss_dict = compute_hybrid_loss(
                        out,
                        labels_t,
                        pos_weight=pos_weight,
                        lambda_bert=lambda_bert,
                        lambda_lex=lambda_lex,
                        lambda_gate=lambda_gate,
                    )
                    raw_loss = loss_dict["loss"]

                if not torch.isfinite(raw_loss):
                    err_msg = (
                        f"Non-finite loss detected in {run_id} at epoch={epoch}, "
                        f"step={global_step}: {raw_loss.item()}"
                    )
                    tracker.mark_failed(
                        err_msg,
                        extra={"epoch": epoch, "global_step": global_step},
                    )
                    raise FloatingPointError(err_msg)

                scaled_loss = raw_loss / float(effective_accum)
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_count += 1
                if accum_count < effective_accum:
                    continue

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scale_before = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    step_executed = float(scaler.get_scale()) >= scale_before
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()
                    step_executed = True

                if step_executed:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                accum_count = 0
                global_step += 1
                step_in_epoch += 1
                last_epoch_seen = epoch
                last_step_in_epoch_seen = step_in_epoch

                if global_step % val_interval_steps == 0:
                    if _run_validation(epoch, step_in_epoch):
                        stopped_early_patience = True
                        break

                if max_steps is not None and global_step >= int(max_steps):
                    if global_step < total_steps:
                        stopped_for_max_steps = True
                    break

            if stopped_early_patience or stopped_for_max_steps:
                _save_last(last_epoch_seen, last_step_in_epoch_seen)
                break

            # Save atomic checkpoint at the end of every epoch
            _save_last(epoch, step_in_epoch)

        if stopped_for_max_steps and not stopped_early_patience and global_step < total_steps:
            _save_last(last_epoch_seen, last_step_in_epoch_seen)
            peak_vram_mb = (
                round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
                if dev.type == "cuda"
                else 0.0
            )
            paused_record = tracker.mark_running(
                {
                    "model_id": canonical_model_id,
                    "protocol": protocol,
                    "seed": seed_int,
                    "input_view": input_col,
                    "global_step": int(global_step),
                    "total_steps": int(total_steps),
                    "best_val_pr_auc": float(best_val_pr_auc),
                    "paused_at_step": int(global_step),
                    "resumable": True,
                    "peak_vram_mb": peak_vram_mb,
                }
            )
            return {
                **paused_record,
                "paused": True,
                "last_state_path": str(last_state_path),
            }

        # Ensure a best checkpoint exists (e.g., if total_steps < val_interval_steps)
        if not best_model_path.is_file():
            _run_validation(last_epoch_seen, last_step_in_epoch_seen)

        # Load best checkpoint and run final evaluation on D_val + all test splits
        best_ckpt = load_checkpoint(best_model_path, map_location="cpu")
        model.load_state_dict(best_ckpt["model_state_dict"])
        model.to(dev)
        model.eval()

        logits_by_split: dict[str, np.ndarray] = {}
        gates_by_split: dict[str, np.ndarray | None] = {}
        for split_name, df in eval_dfs.items():
            split_lex = X_eval[split_name] if (needs_lex and X_eval is not None) else None
            z, g_mean = _predict_split(
                model,
                df,
                input_col=input_col,
                tokenizer=tokenizer,
                lex_feats=split_lex,
                needs_lex=needs_lex,
                batch_size=batch_size_phys * 2,
                max_tokens=max_tokens,
                pad_token_id=pad_token_id,
                device=dev,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            logits_by_split[split_name] = z
            gates_by_split[split_name] = g_mean

        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
            if dev.type == "cuda"
            else 0.0
        )

        return _write_predictions_and_complete(
            tracker=tracker,
            eval_dfs=eval_dfs,
            logits_by_split=logits_by_split,
            gates_by_split=gates_by_split,
            eval_cfg=cfg.evaluation,
            seed=seed_int,
            extra_meta={
                "model_id": canonical_model_id,
                "protocol": protocol,
                "seed": seed_int,
                "input_view": input_col,
                "device": str(dev),
                "amp_dtype": str(amp_dtype),
                "global_step": int(global_step),
                "total_steps": int(total_steps),
                "best_step": int(best_step),
                "best_val_pr_auc": float(best_val_pr_auc),
                "early_stopped": bool(stopped_early_patience),
                "new_params": int(new_params_count),
                "val_history": val_history,
                "peak_vram_mb": peak_vram_mb,
            },
        )
    except KeyboardInterrupt:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if save_last_fn is not None and global_step > 0:
            save_last_fn(last_epoch_seen, last_step_in_epoch_seen)
        raise
    except torch.cuda.OutOfMemoryError as exc:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if save_last_fn is not None and global_step > 0:
            try:
                save_last_fn(last_epoch_seen, last_step_in_epoch_seen)
            except Exception:
                pass
        tracker.mark_failed(
            f"CUDA OOM: {exc}",
            extra={"model_id": canonical_model_id, "global_step": int(global_step)},
        )
        raise
    except Exception as exc:
        if tracker.read_status() is None or tracker.read_status().get("state") != "FAILED":
            tracker.mark_failed(str(exc), extra={"model_id": canonical_model_id})
        raise
    finally:
        model = None
        optimizer = None
        scheduler = None
        scaler = None
        save_last_fn = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def train_suite(
    cfg: ProjectConfig,
    *,
    suite: str,
    models: Sequence[str] | None = None,
    protocol: str = "std",
    seeds: Sequence[int] | None = None,
    resume: bool = False,
    max_steps: int | None = None,
    device: str | torch.device | None = None,
) -> list[dict[str, Any]]:
    """Run all planned models and seeds in a suite, routing nitvob aliases cleanly."""
    if models is not None and len(models) > 0:
        selected_models = list(models)
    else:
        if suite not in SUITE_MODELS:
            raise KeyError(
                f"Unknown suite {suite!r}. Valid suites: {sorted(SUITE_MODELS)}"
            )
        selected_models = list(SUITE_MODELS[suite])

    default_seeds = [int(s) for s in cfg.training["seeds"]]
    if seeds is not None and len(seeds) > 0:
        resolved_seeds = [int(s) for s in seeds]
    elif suite in {"descriptive", "control", "external"}:
        resolved_seeds = [int(cfg.training.get("descriptive_seed", default_seeds[0]))]
    else:
        resolved_seeds = default_seeds

    results: list[dict[str, Any]] = []
    nitvob_ran_seeds: set[int] = set()

    for model_id in selected_models:
        if model_id in NITVOB_ALIASES:
            for seed in resolved_seeds:
                if seed in nitvob_ran_seeds:
                    continue
                nitvob_ran_seeds.add(seed)
                out = run_nitvob_baseline(
                    cfg,
                    device=device,
                    seed=seed,
                    resume=resume,
                )
                results.append(out["B0_Nitvob_OffShelf"])
                results.append(out["C1_B0_on_x_norm"])
            continue

        for seed in resolved_seeds:
            res = train_single_run(
                protocol=protocol,
                model_id=model_id,
                seed=seed,
                cfg=cfg,
                resume=resume,
                device=device,
                max_steps=max_steps,
            )
            results.append(res)

    return results


__all__ = ["SUITE_MODELS", "train_single_run", "train_suite"]
