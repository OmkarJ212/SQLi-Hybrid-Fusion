"""External baseline adapters: nitvob/sqli-detector (B0/C1) & LightGBM (C2)."""

from __future__ import annotations

import contextlib
import gc
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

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
from sqli_fusion.provenance import RunTracker, make_run_id, read_json, sha256_file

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

_STANDARD_EVAL_SPLITS: tuple[str, ...] = (
    "D_val",
    "T_unseen_tamper",
    "T_unseen_domain",
    "T_double_ood",
)
_HARD_NEG_SPLIT: str = "T_hard_neg"
_PRED_META_COLUMNS: tuple[str, ...] = (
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


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, target)


def _extract_cls_embeddings(outputs: Any) -> Any:
    """Extract ``[B, H]`` CLS embedding from HF model outputs or raw tensor."""
    import torch

    if isinstance(outputs, torch.Tensor):
        hidden = outputs
    elif hasattr(outputs, "last_hidden_state"):
        hidden = outputs.last_hidden_state
    elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        hidden = outputs[0]
    elif isinstance(outputs, Mapping) and "last_hidden_state" in outputs:
        hidden = outputs["last_hidden_state"]
    else:
        raise TypeError(f"Unsupported BERT output type: {type(outputs).__name__}")
    return hidden[:, 0, :]


def _tokenize_texts_batch(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
) -> tuple[Any, Any]:
    """Tokenize a batch of strings with HF tokenizer or lightweight test tokenizer."""
    import torch

    str_texts = ["" if t is None else str(t) for t in texts]
    try:
        encoded = tokenizer(
            str_texts,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        if isinstance(encoded, Mapping) and "input_ids" in encoded:
            input_ids = encoded["input_ids"]
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.as_tensor(input_ids, dtype=torch.int64)
            else:
                input_ids = input_ids.to(dtype=torch.int64)
            if "attention_mask" in encoded and encoded["attention_mask"] is not None:
                attention_mask = encoded["attention_mask"]
                if not isinstance(attention_mask, torch.Tensor):
                    attention_mask = torch.as_tensor(attention_mask, dtype=torch.int64)
                else:
                    attention_mask = attention_mask.to(dtype=torch.int64)
            else:
                pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
                attention_mask = (input_ids != pad_id).to(dtype=torch.int64)
            return input_ids, attention_mask
    except TypeError:
        pass

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    cls_id = int(getattr(tokenizer, "cls_token_id", 101) or 101)
    sep_id = int(getattr(tokenizer, "sep_token_id", 102) or 102)
    rows: list[list[int]] = []
    for text in str_texts:
        if hasattr(tokenizer, "encode"):
            ids = list(tokenizer.encode(text))
        else:
            ids = [cls_id, sep_id]
        if not ids:
            ids = [cls_id, sep_id]
        ids = ids[: int(max_length)]
        rows.append([int(x) for x in ids])

    seq_len = max(1, max(len(r) for r in rows))
    input_ids = torch.full((len(rows), seq_len), pad_id, dtype=torch.int64)
    attention_mask = torch.zeros((len(rows), seq_len), dtype=torch.int64)
    for i, r in enumerate(rows):
        input_ids[i, : len(r)] = torch.tensor(r, dtype=torch.int64)
        attention_mask[i, : len(r)] = 1
    return input_ids, attention_mask


def _mine_batch_triplets(
    embeddings: Any,
    labels: Any,
) -> tuple[Any, Any, Any] | None:
    """Mine online batch-hard (hardest positive, hardest negative) triplets."""
    import torch

    y = labels.reshape(-1)
    n = int(y.shape[0])
    if n < 3:
        return None

    with torch.no_grad():
        dists = torch.cdist(embeddings.float(), embeddings.float(), p=2.0)

    anchor_idx: list[int] = []
    pos_idx: list[int] = []
    neg_idx: list[int] = []

    for i in range(n):
        same_mask = y == y[i]
        same_mask[i] = False
        diff_mask = y != y[i]
        same_indices = torch.nonzero(same_mask, as_tuple=False).reshape(-1)
        diff_indices = torch.nonzero(diff_mask, as_tuple=False).reshape(-1)
        if same_indices.numel() == 0 or diff_indices.numel() == 0:
            continue
        p_best = int(same_indices[torch.argmax(dists[i, same_indices])].item())
        n_best = int(diff_indices[torch.argmin(dists[i, diff_indices])].item())
        anchor_idx.append(i)
        pos_idx.append(p_best)
        neg_idx.append(n_best)

    if not anchor_idx:
        return None

    dev = embeddings.device
    a_t = torch.tensor(anchor_idx, dtype=torch.long, device=dev)
    p_t = torch.tensor(pos_idx, dtype=torch.long, device=dev)
    n_t = torch.tensor(neg_idx, dtype=torch.long, device=dev)
    return embeddings[a_t], embeddings[p_t], embeddings[n_t]


def _encode_dataset_cls(
    bert_model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
    max_length: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
) -> np.ndarray:
    """Extract float32 CLS embeddings ``[N, H]`` for a list of strings."""
    import torch

    bert_model.eval()
    chunks: list[np.ndarray] = []
    n_total = len(texts)
    if n_total == 0:
        hidden_size = int(getattr(getattr(bert_model, "config", None), "hidden_size", 768))
        return np.zeros((0, hidden_size), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_total, max(1, int(batch_size))):
            batch_texts = texts[start : start + max(1, int(batch_size))]
            input_ids, attention_mask = _tokenize_texts_batch(
                tokenizer,
                batch_texts,
                max_length=max_length,
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                cls_emb = _extract_cls_embeddings(out)
            chunks.append(cls_emb.detach().float().cpu().numpy())

    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def _load_standard_eval_splits(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Load standard evaluation splits (D_val + T_* + optional T_hard_neg)."""
    std_dir = Path(processed_dir) / "standard"
    eval_dfs: dict[str, pd.DataFrame] = {}
    for split_name in _STANDARD_EVAL_SPLITS:
        path = std_dir / f"{split_name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing frozen standard split {path}. Run `sqli-fusion audit` first."
            )
        eval_dfs[split_name] = pd.read_parquet(path)

    hn_path = std_dir / f"{_HARD_NEG_SPLIT}.parquet"
    if hn_path.is_file():
        hn_df = pd.read_parquet(hn_path)
        if len(hn_df) > 0:
            eval_dfs[_HARD_NEG_SPLIT] = hn_df
    return eval_dfs


def _evaluate_and_persist_nitvob_view(
    *,
    tracker: RunTracker,
    eval_dfs: Mapping[str, pd.DataFrame],
    logits_by_split: Mapping[str, np.ndarray],
    eval_cfg: Mapping[str, Any],
    seed: int,
    extra_meta: Mapping[str, Any],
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
    preds_dir = tracker.run_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for split_name, df in eval_dfs.items():
        z = np.asarray(logits_by_split[split_name], dtype=np.float32).reshape(-1)
        keep_cols = [c for c in _PRED_META_COLUMNS if c in df.columns]
        out_df = df[keep_cols].reset_index(drop=True).copy()
        out_df["logit"] = z
        out_df["prob_cal"] = apply_platt(
            z, float(platt["a"]), float(platt["b"])
        ).astype(np.float32)
        out_df["pred_at_tau"] = (z > float(tau_star)).astype(np.int8)
        _atomic_write_parquet(out_df, preds_dir / f"{split_name}.parquet")
        pred_dfs[split_name] = out_df

        if split_name == _HARD_NEG_SPLIT:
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
    record = tracker.mark_completed(metrics=split_metrics, extra=extra_payload)
    return record


def run_nitvob_baseline(
    cfg: Any,
    *,
    device: str | Any | None = None,
    bert_model: Any | None = None,
    tokenizer: Any | None = None,
    max_samples: int | None = None,
    epochs: int = 2,
    batch_size: int = 32,
    seed: int = 42,
    resume: bool = False,
    max_length: int = 128,
    lr: float = 2e-5,
) -> dict[str, Any]:
    """Train & evaluate ``B0_Nitvob_Repro`` (``B0_Nitvob_OffShelf`` & ``C1_B0_on_x_norm``).

    Loads the locally pinned Kaggle dataset ``data/raw/nitvob/SQL_Query_Dataset.csv``
    (``Query``, ``Label``), fine-tunes ``bert-base-uncased`` (or injected ``bert_model``)
    with ``TripletMarginLoss(margin=1.0)`` on online batch-hard triplets, fits
    ``LogisticRegression(max_iter=1000)`` on CLS embeddings, and evaluates on all
    ``standard/`` splits for BOTH ``B0_Nitvob_OffShelf`` (``x_raw``) and
    ``C1_B0_on_x_norm`` (``x_norm``), persisting prediction Parquets and ``COMPLETED``
    status via ``RunTracker``.
    """
    import torch
    import torch.nn as nn
    from sklearn.linear_model import LogisticRegression

    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    config_hash = compute_config_hash(cfg)
    split_manifest_path = cfg.paths.manifests_dir / "split_manifest.json"
    data_manifest_hash = (
        sha256_file(split_manifest_path) if split_manifest_path.is_file() else ""
    )

    run_id_b0 = make_run_id("std", "B0_Nitvob_OffShelf", seed_int)
    run_id_c1 = make_run_id("std", "C1_B0_on_x_norm", seed_int)

    tracker_b0 = RunTracker(
        cfg.paths.runs_dir,
        run_id_b0,
        registry_path=cfg.paths.registry_path,
        config_hash=config_hash,
        data_manifest_hash=data_manifest_hash,
        lexical_manifest_hash="",
        repo_root=cfg.paths.repo_root,
    )
    tracker_c1 = RunTracker(
        cfg.paths.runs_dir,
        run_id_c1,
        registry_path=cfg.paths.registry_path,
        config_hash=config_hash,
        data_manifest_hash=data_manifest_hash,
        lexical_manifest_hash="",
        repo_root=cfg.paths.repo_root,
    )

    if resume and tracker_b0.is_completed() and tracker_c1.is_completed():
        return {
            "B0_Nitvob_OffShelf": tracker_b0.read_status(),
            "C1_B0_on_x_norm": tracker_c1.read_status(),
            "skipped": True,
        }

    repro_label = str(
        cfg.data.get("external_baseline", {}).get(
            "repro_label_if_no_weights", "B0_Nitvob_Repro"
        )
    )
    nitvob_sha = "unknown"
    versions_path = cfg.paths.manifests_dir / "versions.json"
    if versions_path.is_file():
        try:
            ver = read_json(versions_path)
            nitvob_sha = str(
                ver.get("external_baseline", {}).get("commit_sha", "unknown")
            )
        except (OSError, ValueError):
            pass

    tracker_b0.mark_running(
        {
            "model_id": "B0_Nitvob_OffShelf",
            "effective_baseline_label": repro_label,
            "input_view": "x_raw",
            "protocol": "std",
            "seed": seed_int,
        }
    )
    tracker_c1.mark_running(
        {
            "model_id": "C1_B0_on_x_norm",
            "effective_baseline_label": repro_label,
            "input_view": "x_norm",
            "protocol": "std",
            "seed": seed_int,
        }
    )

    try:
        csv_path = cfg.paths.raw_data_dir / "nitvob" / "SQL_Query_Dataset.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Pinned nitvob Kaggle dataset not found at {csv_path}."
            )
        nitvob_csv_sha = sha256_file(csv_path)

        kaggle_df = pd.read_csv(csv_path)
        if "Query" not in kaggle_df.columns or "Label" not in kaggle_df.columns:
            raise ValueError(
                f"Expected columns ('Query', 'Label') in {csv_path}, "
                f"got {list(kaggle_df.columns)}"
            )
        kaggle_df = kaggle_df.dropna(subset=["Query", "Label"]).reset_index(drop=True)
        kaggle_df["Query"] = kaggle_df["Query"].astype(str)
        kaggle_df["Label"] = kaggle_df["Label"].astype(np.int64)

        if max_samples is not None and len(kaggle_df) > int(max_samples):
            target_n = max(4, int(max_samples))
            rng = np.random.default_rng(seed_int)
            pos_idx = np.flatnonzero(kaggle_df["Label"].to_numpy() == 1)
            neg_idx = np.flatnonzero(kaggle_df["Label"].to_numpy() == 0)
            n_pos = max(2, min(len(pos_idx), int(round(target_n * len(pos_idx) / len(kaggle_df)))))
            n_neg = max(2, min(len(neg_idx), target_n - n_pos))
            if n_pos + n_neg > target_n and n_pos > 2:
                n_pos = max(2, target_n - n_neg)
            chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
            chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
            chosen = np.concatenate([chosen_pos, chosen_neg])
            rng.shuffle(chosen)
            kaggle_df = kaggle_df.iloc[chosen].reset_index(drop=True)

        backbone_name = str(
            cfg.training.get("transformer", {}).get("backbone", "bert-base-uncased")
        )
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(backbone_name)
        if bert_model is None:
            from transformers import AutoModel

            bert_model = AutoModel.from_pretrained(backbone_name)

        bert_model = bert_model.to(dev)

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

        triplet_loss_fn = nn.TripletMarginLoss(margin=1.0, p=2.0)
        optimizer = torch.optim.AdamW(
            [p for p in bert_model.parameters() if p.requires_grad],
            lr=float(lr),
            weight_decay=0.01,
        )

        queries = kaggle_df["Query"].tolist()
        labels_np = kaggle_df["Label"].to_numpy(dtype=np.int64)
        bs = max(2, int(batch_size))
        n_rows = len(queries)
        triplet_steps = 0

        for ep in range(max(0, int(epochs))):
            bert_model.train()
            rng_ep = np.random.default_rng(seed_int + ep * 1009)
            perm = rng_ep.permutation(n_rows)
            for start in range(0, n_rows, bs):
                idx_batch = perm[start : start + bs]
                if len(idx_batch) < 3:
                    continue
                batch_texts = [queries[int(i)] for i in idx_batch]
                batch_labels = torch.tensor(
                    labels_np[idx_batch], dtype=torch.int64, device=dev
                )
                input_ids, attention_mask = _tokenize_texts_batch(
                    tokenizer, batch_texts, max_length=max_length
                )
                input_ids = input_ids.to(dev)
                attention_mask = attention_mask.to(dev)

                optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    out = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                    cls_emb = _extract_cls_embeddings(out)
                    mined = _mine_batch_triplets(cls_emb, batch_labels)
                    if mined is None:
                        continue
                    anchors, positives, negatives = mined
                    loss = triplet_loss_fn(
                        anchors.float(), positives.float(), negatives.float()
                    )

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite TripletMarginLoss in B0_Nitvob_Repro: {loss.item()}"
                    )

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(bert_model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(bert_model.parameters(), max_norm=1.0)
                    optimizer.step()
                triplet_steps += 1

        X_kaggle = _encode_dataset_cls(
            bert_model,
            tokenizer,
            queries,
            batch_size=bs,
            max_length=max_length,
            device=dev,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        clf = LogisticRegression(max_iter=1000, random_state=seed_int)
        clf.fit(X_kaggle, labels_np)

        eval_dfs = _load_standard_eval_splits(cfg.paths.processed_data_dir)

        logits_raw: dict[str, np.ndarray] = {}
        logits_norm: dict[str, np.ndarray] = {}
        for split_name, df in eval_dfs.items():
            raw_texts = df["x_raw"].astype(str).tolist()
            norm_texts = df["x_norm"].astype(str).tolist()

            X_raw = _encode_dataset_cls(
                bert_model,
                tokenizer,
                raw_texts,
                batch_size=bs,
                max_length=max_length,
                device=dev,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            X_norm = _encode_dataset_cls(
                bert_model,
                tokenizer,
                norm_texts,
                batch_size=bs,
                max_length=max_length,
                device=dev,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            logits_raw[split_name] = np.asarray(
                clf.decision_function(X_raw), dtype=np.float32
            ).reshape(-1)
            logits_norm[split_name] = np.asarray(
                clf.decision_function(X_norm), dtype=np.float32
            ).reshape(-1)

        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
            if dev.type == "cuda"
            else 0.0
        )

        common_meta: dict[str, Any] = {
            "effective_baseline_label": repro_label,
            "nitvob_commit_sha": nitvob_sha,
            "nitvob_csv_sha256": nitvob_csv_sha,
            "nitvob_n_train": int(n_rows),
            "nitvob_epochs": int(epochs),
            "nitvob_triplet_steps": int(triplet_steps),
            "nitvob_triplet_margin": 1.0,
            "seed": seed_int,
            "protocol": "std",
            "peak_vram_mb": peak_vram_mb,
        }

        rec_b0 = _evaluate_and_persist_nitvob_view(
            tracker=tracker_b0,
            eval_dfs=eval_dfs,
            logits_by_split=logits_raw,
            eval_cfg=cfg.evaluation,
            seed=seed_int,
            extra_meta={
                **common_meta,
                "model_id": "B0_Nitvob_OffShelf",
                "input_view": "x_raw",
            },
        )
        rec_c1 = _evaluate_and_persist_nitvob_view(
            tracker=tracker_c1,
            eval_dfs=eval_dfs,
            logits_by_split=logits_norm,
            eval_cfg=cfg.evaluation,
            seed=seed_int,
            extra_meta={
                **common_meta,
                "model_id": "C1_B0_on_x_norm",
                "input_view": "x_norm",
            },
        )
        return {
            "B0_Nitvob_OffShelf": rec_b0,
            "C1_B0_on_x_norm": rec_c1,
            "effective_baseline_label": repro_label,
            "peak_vram_mb": peak_vram_mb,
        }
    except Exception as exc:
        tracker_b0.mark_failed(str(exc), extra={"model_id": "B0_Nitvob_OffShelf"})
        tracker_c1.mark_failed(str(exc), extra={"model_id": "C1_B0_on_x_norm"})
        raise
    finally:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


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
