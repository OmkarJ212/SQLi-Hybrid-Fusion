"""Seed-averaged-delta cluster block bootstrap, Holm-Bonferroni & NI gate (Step 5)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MetricFn = Callable[[pd.DataFrame], float]


def _default_pr_auc_df(df: pd.DataFrame) -> float:
    labels = df["label"].to_numpy(dtype=np.int64)
    if np.unique(labels).size < 2:
        return float("nan")
    logits = df["logit"].to_numpy(dtype=np.float64)
    return float(average_precision_score(labels, logits))


def _normalize_cluster_key(value: Any, row_idx: int) -> str:
    """Return cluster key string, or unique singleton ID when empty/missing."""
    if value is None:
        return f"__row_{row_idx}"
    if isinstance(value, float) and np.isnan(value):
        return f"__row_{row_idx}"
    try:
        if pd.isna(value):
            return f"__row_{row_idx}"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return f"__row_{row_idx}"
    return text


def _build_cluster_index(
    ref_df: pd.DataFrame,
    *,
    malicious_cluster_col: str,
    benign_cluster_col: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Pre-index integer row arrays per malicious and benign cluster."""
    labels = ref_df["label"].to_numpy(dtype=np.int64)
    mal_clusters: dict[str, list[int]] = {}
    ben_clusters: dict[str, list[int]] = {}

    has_mal_col = malicious_cluster_col in ref_df.columns
    has_ben_col = benign_cluster_col in ref_df.columns
    mal_vals = ref_df[malicious_cluster_col].tolist() if has_mal_col else None
    ben_vals = ref_df[benign_cluster_col].tolist() if has_ben_col else None

    for i, label in enumerate(labels.tolist()):
        if label == 1:
            key = _normalize_cluster_key(mal_vals[i] if mal_vals is not None else None, i)
            mal_clusters.setdefault(key, []).append(i)
        else:
            key = _normalize_cluster_key(ben_vals[i] if ben_vals is not None else None, i)
            ben_clusters.setdefault(key, []).append(i)

    mal_arrays = [np.asarray(rows, dtype=np.int64) for _, rows in sorted(mal_clusters.items())]
    ben_arrays = [np.asarray(rows, dtype=np.int64) for _, rows in sorted(ben_clusters.items())]
    return mal_arrays, ben_arrays


def _sample_cluster_indices(
    mal_arrays: list[np.ndarray],
    ben_arrays: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one stratified cluster bootstrap index vector with replacement."""
    parts: list[np.ndarray] = []
    if mal_arrays:
        sampled_mal = rng.integers(0, len(mal_arrays), size=len(mal_arrays))
        parts.extend(mal_arrays[k] for k in sampled_mal.tolist())
    if ben_arrays:
        sampled_ben = rng.integers(0, len(ben_arrays), size=len(ben_arrays))
        parts.extend(ben_arrays[k] for k in sampled_ben.tolist())
    if not parts:
        raise ValueError("Cannot resample from empty cluster index.")
    return np.concatenate(parts)


def _validate_per_seed_records(
    per_seed_records: Mapping[int, Mapping[str, pd.DataFrame]],
) -> tuple[list[int], pd.DataFrame]:
    """Validate row alignment, labels, and required columns across all seeds."""
    if not per_seed_records:
        raise ValueError("per_seed_records must be non-empty.")

    sorted_seeds = sorted(int(s) for s in per_seed_records.keys())
    seed_lookup = {int(s): per_seed_records[s] for s in per_seed_records.keys()}

    ref_df: pd.DataFrame | None = None
    ref_labels: np.ndarray | None = None

    for s in sorted_seeds:
        pair = seed_lookup[s]
        if "model_a" not in pair or "model_b" not in pair:
            raise ValueError(f"Seed {s} must contain both 'model_a' and 'model_b' DataFrames.")
        df_a = pair["model_a"]
        df_b = pair["model_b"]
        for side, df in (("model_a", df_a), ("model_b", df_b)):
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"Seed {s} '{side}' must be a pandas DataFrame.")
            if df.empty:
                raise ValueError(f"Seed {s} '{side}' must be non-empty.")
            missing = [c for c in ("label", "logit") if c not in df.columns]
            if missing:
                raise ValueError(f"Seed {s} '{side}' missing required columns: {missing}.")

        labels_a = df_a["label"].to_numpy(dtype=np.int64)
        labels_b = df_b["label"].to_numpy(dtype=np.int64)
        if labels_a.size != labels_b.size or not np.array_equal(labels_a, labels_b):
            raise ValueError(f"Seed {s} model_a and model_b must be row-aligned with equal labels.")

        if ref_df is None:
            ref_df = df_a.reset_index(drop=True)
            ref_labels = labels_a
        elif labels_a.size != ref_labels.size or not np.array_equal(labels_a, ref_labels):
            raise ValueError(
                f"Seed {s} labels are not row-aligned with reference seed {sorted_seeds[0]}."
            )

    assert ref_df is not None
    return sorted_seeds, ref_df


def _two_sided_bootstrap_pvalue(delta_bar: np.ndarray) -> float:
    """Compute exact finite-sample two-sided bootstrap p-value."""
    valid = delta_bar[np.isfinite(delta_bar)]
    if valid.size == 0:
        return float("nan")
    n_le = int(np.sum(valid <= 0.0))
    n_ge = int(np.sum(valid >= 0.0))
    return float(min(1.0, (1 + 2 * min(n_le, n_ge)) / (valid.size + 1)))


def _compute_seed_delta_arrays(
    per_seed_records: Mapping[int, Mapping[str, pd.DataFrame]],
    sorted_seeds: list[int],
    mal_arrays: list[np.ndarray],
    ben_arrays: list[np.ndarray],
    *,
    metric_fn: MetricFn | None,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[dict[int, float], np.ndarray]:
    """Compute exact point deltas per seed and resampled seed-averaged delta_bar vector."""
    seed_lookup = {int(s): per_seed_records[s] for s in per_seed_records.keys()}
    use_fast_pr_auc = metric_fn is None
    fn = _default_pr_auc_df if metric_fn is None else metric_fn

    dfs_a: dict[int, pd.DataFrame] = {}
    dfs_b: dict[int, pd.DataFrame] = {}
    labels_by_seed: dict[int, np.ndarray] = {}
    logits_a_by_seed: dict[int, np.ndarray] = {}
    logits_b_by_seed: dict[int, np.ndarray] = {}

    per_seed_deltas: dict[int, float] = {}
    for s in sorted_seeds:
        df_a = seed_lookup[s]["model_a"].reset_index(drop=True)
        df_b = seed_lookup[s]["model_b"].reset_index(drop=True)
        dfs_a[s] = df_a
        dfs_b[s] = df_b
        if use_fast_pr_auc:
            y = df_a["label"].to_numpy(dtype=np.int64)
            za = df_a["logit"].to_numpy(dtype=np.float64)
            zb = df_b["logit"].to_numpy(dtype=np.float64)
            labels_by_seed[s] = y
            logits_a_by_seed[s] = za
            logits_b_by_seed[s] = zb
            if np.unique(y).size < 2:
                per_seed_deltas[s] = float("nan")
            else:
                per_seed_deltas[s] = float(
                    average_precision_score(y, za) - average_precision_score(y, zb)
                )
        else:
            per_seed_deltas[s] = float(fn(df_a) - fn(df_b))

    delta_bar = np.empty(int(n_resamples), dtype=np.float64)
    n_seeds = len(sorted_seeds)
    for b in range(int(n_resamples)):
        idx = _sample_cluster_indices(mal_arrays, ben_arrays, rng)
        seed_sum = 0.0
        seed_count = 0
        for s in sorted_seeds:
            if use_fast_pr_auc:
                y_sub = labels_by_seed[s][idx]
                if np.unique(y_sub).size < 2:
                    continue
                d_s = float(
                    average_precision_score(y_sub, logits_a_by_seed[s][idx])
                    - average_precision_score(y_sub, logits_b_by_seed[s][idx])
                )
            else:
                d_s = float(fn(dfs_a[s].iloc[idx]) - fn(dfs_b[s].iloc[idx]))
            if np.isfinite(d_s):
                seed_sum += d_s
                seed_count += 1
        delta_bar[b] = seed_sum / seed_count if seed_count > 0 else float("nan")
        if seed_count == 0 and n_seeds > 0:
            delta_bar[b] = float("nan")

    return per_seed_deltas, delta_bar


def seed_averaged_delta_cluster_bootstrap(
    per_seed_records: Mapping[int, Mapping[str, pd.DataFrame]],
    metric_fn: MetricFn | None = None,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    malicious_cluster_col: str = "attack_id",
    benign_cluster_col: str = "query_template_id",
) -> dict[str, Any]:
    """Average per-seed metric differences inside each cluster bootstrap resample.

    Never averages raw logits across seeds: within each cluster resample ``b``,
    computes ``delta_s = metric_fn(df_a_s[idx]) - metric_fn(df_b_s[idx])``
    independently per seed ``s`` and stores ``delta_bar[b] = mean_s(delta_s)``.
    """
    if int(n_resamples) < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

    sorted_seeds, ref_df = _validate_per_seed_records(per_seed_records)
    mal_arrays, ben_arrays = _build_cluster_index(
        ref_df,
        malicious_cluster_col=malicious_cluster_col,
        benign_cluster_col=benign_cluster_col,
    )
    rng = np.random.default_rng(int(seed))
    per_seed_deltas, delta_bar = _compute_seed_delta_arrays(
        per_seed_records,
        sorted_seeds,
        mal_arrays,
        ben_arrays,
        metric_fn=metric_fn,
        n_resamples=int(n_resamples),
        rng=rng,
    )

    finite_point = [d for d in per_seed_deltas.values() if np.isfinite(d)]
    point_delta = float(np.mean(finite_point)) if finite_point else float("nan")
    wins = int(sum(d > 0.0 for d in finite_point))

    valid_boot = delta_bar[np.isfinite(delta_bar)]
    if valid_boot.size > 0:
        ci_low = float(np.percentile(valid_boot, 2.5))
        ci_high = float(np.percentile(valid_boot, 97.5))
        p_value = _two_sided_bootstrap_pvalue(valid_boot)
    else:
        ci_low = float("nan")
        ci_high = float("nan")
        p_value = float("nan")

    return {
        "point_delta": point_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "per_seed_deltas": per_seed_deltas,
        "wins": wins,
        "n_seeds": len(sorted_seeds),
        "n_resamples": int(n_resamples),
    }


def seed_averaged_delta_lofo_bootstrap(
    per_fold_records: Mapping[str, Mapping[int, Mapping[str, pd.DataFrame]]],
    metric_fn: MetricFn | None = None,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    malicious_cluster_col: str = "attack_id",
    benign_cluster_col: str = "query_template_id",
) -> dict[str, Any]:
    """Composite LOFO bootstrap averaging fold-level seed-averaged deltas per resample.

    For ``per_fold_records = {"F2": per_seed_f2, "F4": per_seed_f4}``, computes
    ``0.5 * (delta_bar_F2[b] + delta_bar_F4[b])`` inside each bootstrap draw ``b``.
    """
    if not per_fold_records:
        raise ValueError("per_fold_records must be non-empty.")
    if int(n_resamples) < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

    fold_names = sorted(str(f) for f in per_fold_records.keys())
    parent_ss = np.random.SeedSequence(int(seed))
    child_seqs = parent_ss.spawn(len(fold_names))

    fold_delta_bars: list[np.ndarray] = []
    fold_results: dict[str, dict[str, Any]] = {}
    fold_point_deltas: list[float] = []
    seed_delta_lists: dict[int, list[float]] = {}

    for fold_name, child_seq in zip(fold_names, child_seqs, strict=True):
        records = per_fold_records[fold_name]
        sorted_seeds, ref_df = _validate_per_seed_records(records)
        mal_arrays, ben_arrays = _build_cluster_index(
            ref_df,
            malicious_cluster_col=malicious_cluster_col,
            benign_cluster_col=benign_cluster_col,
        )
        rng = np.random.default_rng(child_seq)
        per_seed_deltas, delta_bar = _compute_seed_delta_arrays(
            records,
            sorted_seeds,
            mal_arrays,
            ben_arrays,
            metric_fn=metric_fn,
            n_resamples=int(n_resamples),
            rng=rng,
        )
        fold_delta_bars.append(delta_bar)
        finite_point = [d for d in per_seed_deltas.values() if np.isfinite(d)]
        f_point = float(np.mean(finite_point)) if finite_point else float("nan")
        fold_point_deltas.append(f_point)
        valid_f = delta_bar[np.isfinite(delta_bar)]
        fold_results[fold_name] = {
            "point_delta": f_point,
            "ci_low": float(np.percentile(valid_f, 2.5)) if valid_f.size else float("nan"),
            "ci_high": float(np.percentile(valid_f, 97.5)) if valid_f.size else float("nan"),
            "p_value": _two_sided_bootstrap_pvalue(valid_f),
            "per_seed_deltas": per_seed_deltas,
            "wins": int(sum(d > 0.0 for d in finite_point)),
            "n_seeds": len(sorted_seeds),
        }
        for s, d in per_seed_deltas.items():
            if np.isfinite(d):
                seed_delta_lists.setdefault(s, []).append(d)

    stacked = np.vstack(fold_delta_bars)
    composite_bar = np.nanmean(stacked, axis=0)
    valid_comp = composite_bar[np.isfinite(composite_bar)]

    finite_fold_points = [p for p in fold_point_deltas if np.isfinite(p)]
    point_delta = float(np.mean(finite_fold_points)) if finite_fold_points else float("nan")
    avg_seed_deltas = {s: float(np.mean(vals)) for s, vals in sorted(seed_delta_lists.items())}
    wins = int(sum(d > 0.0 for d in avg_seed_deltas.values()))

    return {
        "point_delta": point_delta,
        "ci_low": float(np.percentile(valid_comp, 2.5)) if valid_comp.size else float("nan"),
        "ci_high": float(np.percentile(valid_comp, 97.5)) if valid_comp.size else float("nan"),
        "p_value": _two_sided_bootstrap_pvalue(valid_comp),
        "per_seed_deltas": avg_seed_deltas,
        "per_fold": fold_results,
        "folds": fold_names,
        "wins": wins,
        "n_seeds": len(avg_seed_deltas),
        "n_resamples": int(n_resamples),
    }


def holm_bonferroni(p_values: Mapping[str, float], *, alpha: float = 0.05) -> dict[str, Any]:
    """Apply exact step-down Holm-Bonferroni adjustment with monotonicity enforced."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha < 1, got {alpha!r}.")
    if not p_values:
        raise ValueError("p_values must be non-empty.")

    items: list[tuple[str, float]] = []
    for name, raw_p in p_values.items():
        val = float(raw_p)
        if not np.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"p-value for '{name}' must be finite in [0, 1], got {raw_p!r}.")
        items.append((str(name), val))

    items.sort(key=lambda pair: (pair[1], pair[0]))
    m = len(items)
    results: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True

    for idx, (name, raw_p) in enumerate(items):
        rank = idx + 1
        adj = min(1.0, max(running_max, (m - idx) * raw_p))
        running_max = adj
        if still_rejecting and adj <= float(alpha):
            reject = True
        else:
            still_rejecting = False
            reject = False
        results[name] = {
            "raw_p": float(raw_p),
            "adjusted_p": float(adj),
            "rank": int(rank),
            "reject": bool(reject),
        }

    return {"alpha": float(alpha), "results": results}


def check_non_inferiority_tpr(
    lower_ci_delta_tpr: float,
    *,
    margin: float = -0.01,
) -> bool:
    """Verify 95% lower CI bound of delta TPR(tau*) >= margin (default -0.01)."""
    bound = float(lower_ci_delta_tpr)
    if not np.isfinite(bound):
        return False
    return bool(bound >= float(margin))


__all__ = [
    "check_non_inferiority_tpr",
    "holm_bonferroni",
    "seed_averaged_delta_cluster_bootstrap",
    "seed_averaged_delta_lofo_bootstrap",
]
