"""Full evaluation runner: tables, late fusion, zero-overlap audit & confirmatory stats."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sqli_fusion.evaluation.bootstrap import (
    check_non_inferiority_tpr,
    holm_bonferroni,
    seed_averaged_delta_cluster_bootstrap,
    seed_averaged_delta_lofo_bootstrap,
)
from sqli_fusion.evaluation.calibration import (
    apply_platt,
    fit_late_fusion_stack,
    fit_platt_calibrator,
    select_threshold_at_fpr,
)
from sqli_fusion.evaluation.metrics import (
    compute_hard_neg_metrics,
    compute_per_tamper_breakdown,
    compute_slice_metrics,
)
from sqli_fusion.provenance import atomic_write_json, read_json

logger = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^(?P<protocol>.+?)__(?P<model_id>.+?)__seed(?P<seed>\d+)$")

_MAIN_MODELS = [
    "B0_Nitvob_OffShelf",
    "B1_Lexical_Only",
    "B2_BERT_Retrained",
    "H1_Symmetric_Concat",
    "H2_Gated_Hybrid",
]
_COMPONENT_MODELS = [
    "H1_Symmetric_Concat",
    "A1_GateOnly",
    "A2_Gate_ModDrop",
    "A3_Gate_ModDrop_Aux",
    "H2_Gated_Hybrid",
]
_CONTROL_MODELS = [
    "B0_Nitvob_OffShelf",
    "C1_B0_on_x_norm",
    "B0b_CharTFIDF_LR",
    "C2_B1_LightGBM",
    "C3_LateFusion_Stack",
    "C4_BERT_Raw",
]
_STD_TEST_SPLITS = ("T_unseen_tamper", "T_unseen_domain", "T_double_ood", "T_hard_neg")


def _parse_run_id(run_id: str) -> tuple[str, str, int] | None:
    match = _RUN_ID_RE.match(run_id)
    if not match:
        return None
    return match.group("protocol"), match.group("model_id"), int(match.group("seed"))


def _fmt(val: float | None, *, pct: bool = False, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    fval = float(val)
    if not math.isfinite(fval):
        return "n/a"
    return f"{fval * 100:.2f}%" if pct else f"{fval:.{digits}f}"


def _fmt_mean_std(vals: list[float], *, pct: bool = False, digits: int = 4) -> str:
    finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not finite:
        return "n/a"
    mean = float(np.mean(finite))
    if len(finite) == 1:
        return _fmt(mean, pct=pct, digits=digits)
    std = float(np.std(finite, ddof=1))
    if pct:
        return f"{mean * 100:.2f}% ± {std * 100:.2f}%"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _discover_completed_runs(
    runs_dir: Path,
    *,
    protocol: str,
) -> list[dict[str, Any]]:
    """Scan runs/*/status.json for COMPLETED runs in ``protocol`` or ``lofo_F*``."""
    if not runs_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for status_path in sorted(runs_dir.glob("*/status.json")):
        status = read_json(status_path)
        if status.get("state") != "COMPLETED":
            continue
        run_id = str(status.get("run_id") or status_path.parent.name)
        parsed = _parse_run_id(run_id)
        if parsed is None:
            logger.warning("Skipping unrecognized run_id format: %s", run_id)
            continue
        run_proto, model_id, seed = parsed
        if run_proto != protocol and not run_proto.startswith("lofo_F"):
            continue
        records.append(
            {
                "run_id": run_id,
                "protocol": run_proto,
                "model_id": model_id,
                "seed": seed,
                "run_dir": status_path.parent,
                "preds_dir": status_path.parent / "predictions",
                "status": status,
                "data_manifest_hash": str(status.get("data_manifest_hash") or ""),
                "lexical_manifest_hash": str(status.get("lexical_manifest_hash") or ""),
            }
        )
    return records


def _check_provenance_consistency(
    runs: list[dict[str, Any]],
    *,
    allow_mixed_hashes: bool,
) -> dict[str, Any]:
    """Assert identical data_manifest_hash and lexical_manifest_hash across runs."""
    data_hashes = sorted({r["data_manifest_hash"] for r in runs if r["data_manifest_hash"]})
    lex_hashes = sorted({r["lexical_manifest_hash"] for r in runs if r["lexical_manifest_hash"]})
    consistent = len(data_hashes) <= 1 and len(lex_hashes) <= 1
    if not consistent and not allow_mixed_hashes:
        details = []
        if len(data_hashes) > 1:
            details.append(f"data_manifest_hash={data_hashes}")
        if len(lex_hashes) > 1:
            details.append(f"lexical_manifest_hash={lex_hashes}")
        raise ValueError(
            "Provenance hash mismatch across completed runs ("
            + "; ".join(details)
            + "). Pass allow_mixed_hashes=True / --allow-mixed-hashes to override."
        )
    return {
        "consistent": consistent,
        "allow_mixed_hashes": bool(allow_mixed_hashes),
        "data_manifest_hashes": data_hashes,
        "lexical_manifest_hashes": lex_hashes,
    }


def _load_train_norm_hashes(cfg: Any, run_protocol: str) -> set[str] | None:
    """Load D_train norm_hash set for the symmetric zero-overlap audit."""
    processed_dir = Path(cfg.paths.processed_data_dir)
    if run_protocol == "std":
        candidates = [processed_dir / "standard" / "D_train.parquet"]
    elif run_protocol.startswith("lofo_"):
        fold = run_protocol.split("_", 1)[1]
        candidates = [processed_dir / "lofo" / fold / "D_train.parquet"]
    else:
        candidates = [processed_dir / run_protocol / "D_train.parquet"]

    for path in candidates:
        if path.is_file():
            df = pd.read_parquet(path, columns=["norm_hash"])
            return set(df["norm_hash"].dropna().astype(str).tolist())
    return None


def _evaluate_run_from_parquets(
    run: dict[str, Any],
    *,
    val_fpr_target: float,
    matched_fpr_targets: tuple[float, ...],
    platt_folds: int,
    train_norm_hashes: set[str] | None,
) -> dict[str, Any] | None:
    """Load D_val and available test prediction parquets and compute fresh metrics."""
    preds_dir: Path = run["preds_dir"]
    val_path = preds_dir / "D_val.parquet"
    if not val_path.is_file():
        logger.warning("Missing D_val.parquet for %s; skipping.", run["run_id"])
        return None

    val_df = pd.read_parquet(val_path)
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    val_logits = val_df["logit"].to_numpy(dtype=np.float64)
    benign_val_logits = val_logits[val_labels == 0]
    tau_star = select_threshold_at_fpr(benign_val_logits, target_fpr=val_fpr_target)
    platt_params = fit_platt_calibrator(
        val_logits,
        val_labels,
        diagnostic_folds=platt_folds,
        seed=int(run["seed"]),
    )

    split_metrics: dict[str, dict[str, float]] = {}
    zero_overlap_metrics: dict[str, dict[str, float]] = {}
    pred_dfs: dict[str, pd.DataFrame] = {"D_val": val_df}
    tamper_frames: list[pd.DataFrame] = []

    val_metrics = compute_slice_metrics(
        val_logits,
        val_labels,
        tau_star=tau_star,
        matched_fpr_targets=matched_fpr_targets,
        platt_params=platt_params,
    )
    split_metrics["D_val"] = val_metrics

    for pq_path in sorted(preds_dir.glob("*.parquet")):
        split_name = pq_path.stem
        if split_name == "D_val":
            continue
        df = pd.read_parquet(pq_path)
        df = df.copy()
        df["pred_at_tau"] = (df["logit"].to_numpy(dtype=np.float64) > tau_star).astype(np.int8)
        df["tau_star"] = float(tau_star)
        pred_dfs[split_name] = df

        if split_name == "T_hard_neg":
            strata = df["stratum"] if "stratum" in df.columns else df["domain"]
            hn_m = compute_hard_neg_metrics(df["logit"], strata, tau_star=tau_star)
            split_metrics[split_name] = hn_m
            if train_norm_hashes is not None and "norm_hash" in df.columns:
                mask = ~df["norm_hash"].astype(str).isin(train_norm_hashes)
                if int(mask.sum()) > 0:
                    sub = df.loc[mask]
                    sub_strata = sub["stratum"] if "stratum" in sub.columns else sub["domain"]
                    zo = compute_hard_neg_metrics(sub["logit"], sub_strata, tau_star=tau_star)
                    zo["n_overlap_dropped"] = float(int((~mask).sum()))
                    zero_overlap_metrics[split_name] = zo
        else:
            sm = compute_slice_metrics(
                df["logit"],
                df["label"],
                tau_star=tau_star,
                matched_fpr_targets=matched_fpr_targets,
                platt_params=platt_params,
            )
            split_metrics[split_name] = sm

            if train_norm_hashes is not None and "norm_hash" in df.columns:
                mask = ~df["norm_hash"].astype(str).isin(train_norm_hashes)
                if int(mask.sum()) > 0:
                    sub = df.loc[mask]
                    zo = compute_slice_metrics(
                        sub["logit"],
                        sub["label"],
                        tau_star=tau_star,
                        matched_fpr_targets=matched_fpr_targets,
                        platt_params=platt_params,
                    )
                    zo["n_overlap_dropped"] = float(int((~mask).sum()))
                    zero_overlap_metrics[split_name] = zo

            required = {"label", "logit", "tamper_method", "tamper_family", "attack_technique"}
            if required.issubset(df.columns) and (df["label"] == 1).any():
                tb = compute_per_tamper_breakdown(
                    df,
                    tau_star=tau_star,
                    fpr_target=val_fpr_target,
                )
                if not tb.empty:
                    tb.insert(0, "split", split_name)
                    tb.insert(0, "seed", int(run["seed"]))
                    tb.insert(0, "model_id", run["model_id"])
                    tb.insert(0, "protocol", run["protocol"])
                    tamper_frames.append(tb)

    return {
        "run_id": run["run_id"],
        "protocol": run["protocol"],
        "model_id": run["model_id"],
        "seed": int(run["seed"]),
        "tau_star": float(tau_star),
        "platt": platt_params,
        "metrics": split_metrics,
        "zero_overlap": zero_overlap_metrics,
        "pred_dfs": pred_dfs,
        "tamper_frames": tamper_frames,
    }


def _fit_c3_late_fusion_runs(
    evaluated_runs: list[dict[str, Any]],
    *,
    protocol: str,
    val_fpr_target: float,
    matched_fpr_targets: tuple[float, ...],
    platt_folds: int,
    train_norm_hashes: set[str] | None,
) -> list[dict[str, Any]]:
    """Synthesize C3_LateFusion_Stack runs for every matching seed of (B2, B1)."""
    b2_by_seed = {
        r["seed"]: r
        for r in evaluated_runs
        if r["protocol"] == protocol and r["model_id"] == "B2_BERT_Retrained"
    }
    b1_by_seed = {
        r["seed"]: r
        for r in evaluated_runs
        if r["protocol"] == protocol and r["model_id"] == "B1_Lexical_Only"
    }
    common_seeds = sorted(set(b2_by_seed.keys()) & set(b1_by_seed.keys()))
    if not common_seeds:
        return []

    c3_runs: list[dict[str, Any]] = []
    for seed in common_seeds:
        r_b2 = b2_by_seed[seed]
        r_b1 = b1_by_seed[seed]
        val_b2 = r_b2["pred_dfs"]["D_val"]
        val_b1 = r_b1["pred_dfs"]["D_val"]
        if len(val_b2) != len(val_b1) or not np.array_equal(
            val_b2["label"].to_numpy(), val_b1["label"].to_numpy()
        ):
            logger.warning("Skipping C3_LateFusion_Stack seed %d: D_val misalignment.", seed)
            continue

        stack = fit_late_fusion_stack(
            val_b2["logit"].to_numpy(dtype=np.float64),
            val_b1["logit"].to_numpy(dtype=np.float64),
            val_b2["label"].to_numpy(dtype=np.int64),
            diagnostic_folds=platt_folds,
            seed=seed,
        )
        w1, w2, b = float(stack["w1"]), float(stack["w2"]), float(stack["b"])

        def _combine(df_b2: pd.DataFrame, df_b1: pd.DataFrame) -> np.ndarray:
            return (
                w1 * df_b2["logit"].to_numpy(dtype=np.float64)
                + w2 * df_b1["logit"].to_numpy(dtype=np.float64)
                + b
            )

        val_z = _combine(val_b2, val_b1)
        val_y = val_b2["label"].to_numpy(dtype=np.int64)
        tau_star = select_threshold_at_fpr(val_z[val_y == 0], target_fpr=val_fpr_target)
        platt = fit_platt_calibrator(val_z, val_y, diagnostic_folds=platt_folds, seed=seed)

        split_metrics: dict[str, dict[str, float]] = {
            "D_val": compute_slice_metrics(
                val_z,
                val_y,
                tau_star=tau_star,
                matched_fpr_targets=matched_fpr_targets,
                platt_params=platt,
            )
        }
        zero_overlap_metrics: dict[str, dict[str, float]] = {}
        pred_dfs: dict[str, pd.DataFrame] = {}

        val_out = val_b2.copy()
        val_out["logit"] = val_z
        val_out["prob_cal"] = apply_platt(val_z, float(platt["a"]), float(platt["b"]))
        val_out["pred_at_tau"] = (val_z > tau_star).astype(np.int8)
        val_out["tau_star"] = float(tau_star)
        pred_dfs["D_val"] = val_out

        common_splits = sorted(
            (set(r_b2["pred_dfs"].keys()) & set(r_b1["pred_dfs"].keys())) - {"D_val"}
        )
        for split_name in common_splits:
            d2 = r_b2["pred_dfs"][split_name]
            d1 = r_b1["pred_dfs"][split_name]
            if len(d2) != len(d1) or not np.array_equal(
                d2["label"].to_numpy(), d1["label"].to_numpy()
            ):
                logger.warning(
                    "Skipping C3_LateFusion_Stack seed %d split %s: misalignment.",
                    seed,
                    split_name,
                )
                continue
            z = _combine(d2, d1)
            df_out = d2.copy()
            df_out["logit"] = z
            df_out["prob_cal"] = apply_platt(z, float(platt["a"]), float(platt["b"]))
            df_out["pred_at_tau"] = (z > tau_star).astype(np.int8)
            df_out["tau_star"] = float(tau_star)
            pred_dfs[split_name] = df_out

            if split_name == "T_hard_neg":
                strata = df_out["stratum"] if "stratum" in df_out.columns else df_out["domain"]
                split_metrics[split_name] = compute_hard_neg_metrics(z, strata, tau_star=tau_star)
                if train_norm_hashes is not None and "norm_hash" in df_out.columns:
                    mask = ~df_out["norm_hash"].astype(str).isin(train_norm_hashes)
                    if int(mask.sum()) > 0:
                        sub = df_out.loc[mask]
                        sub_s = sub["stratum"] if "stratum" in sub.columns else sub["domain"]
                        zo = compute_hard_neg_metrics(sub["logit"], sub_s, tau_star=tau_star)
                        zo["n_overlap_dropped"] = float(int((~mask).sum()))
                        zero_overlap_metrics[split_name] = zo
            else:
                split_metrics[split_name] = compute_slice_metrics(
                    z,
                    df_out["label"],
                    tau_star=tau_star,
                    matched_fpr_targets=matched_fpr_targets,
                    platt_params=platt,
                )
                if train_norm_hashes is not None and "norm_hash" in df_out.columns:
                    mask = ~df_out["norm_hash"].astype(str).isin(train_norm_hashes)
                    if int(mask.sum()) > 0:
                        sub = df_out.loc[mask]
                        zo = compute_slice_metrics(
                            sub["logit"],
                            sub["label"],
                            tau_star=tau_star,
                            matched_fpr_targets=matched_fpr_targets,
                            platt_params=platt,
                        )
                        zo["n_overlap_dropped"] = float(int((~mask).sum()))
                        zero_overlap_metrics[split_name] = zo

        c3_runs.append(
            {
                "run_id": f"{protocol}__C3_LateFusion_Stack__seed{seed}",
                "protocol": protocol,
                "model_id": "C3_LateFusion_Stack",
                "seed": seed,
                "tau_star": float(tau_star),
                "platt": platt,
                "stack": stack,
                "metrics": split_metrics,
                "zero_overlap": zero_overlap_metrics,
                "pred_dfs": pred_dfs,
                "tamper_frames": [],
            }
        )
    return c3_runs


def _group_by_model(
    runs: list[dict[str, Any]],
    *,
    protocol: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        if run["protocol"] == protocol:
            grouped.setdefault(run["model_id"], []).append(run)
    for model_id in grouped:
        grouped[model_id].sort(key=lambda r: r["seed"])
    return grouped


def _extract_metric_list(
    runs: list[dict[str, Any]],
    split: str,
    key: str,
    *,
    source: str = "metrics",
) -> list[float]:
    vals: list[float] = []
    for r in runs:
        val = r.get(source, {}).get(split, {}).get(key)
        if val is not None and math.isfinite(float(val)):
            vals.append(float(val))
    return vals


def _run_confirmatory_analysis(
    evaluated_runs: list[dict[str, Any]],
    cfg: Any,
    *,
    protocol: str,
) -> dict[str, Any]:
    """Execute pre-registered confirmatory bootstrap, Holm-Bonferroni & NI gate."""
    conf_cfg = cfg.evaluation.get("confirmatory", {})
    primary_model = str(conf_cfg.get("primary_model", "H2_Gated_Hybrid"))
    comparator_model = str(conf_cfg.get("comparator_model", "B2_BERT_Retrained"))
    alpha = float(conf_cfg.get("alpha", 0.05))
    n_resamples = int(conf_cfg.get("bootstrap_resamples", 2000))
    mal_col = str(conf_cfg.get("malicious_cluster_col", "attack_id"))
    ben_col = str(conf_cfg.get("benign_cluster_col", "query_template_id"))
    ni_margin = float(conf_cfg.get("non_inferiority_margin_tpr", -0.01))

    promote_lofo = False
    stage0_path = Path(cfg.paths.manifests_dir) / "stage0_decision.json"
    if stage0_path.is_file():
        s0 = read_json(stage0_path)
        promote_lofo = bool(s0.get("gate_decision", {}).get("promote_lofo_and_hard_neg", False))

    std_grouped = _group_by_model(evaluated_runs, protocol=protocol)
    prim_std = {r["seed"]: r for r in std_grouped.get(primary_model, [])}
    comp_std = {r["seed"]: r for r in std_grouped.get(comparator_model, [])}
    common_std_seeds = sorted(set(prim_std.keys()) & set(comp_std.keys()))

    payload: dict[str, Any] = {
        "primary_model": primary_model,
        "comparator_model": comparator_model,
        "protocol": protocol,
        "alpha": alpha,
        "bootstrap_resamples": n_resamples,
        "non_inferiority_margin_tpr": ni_margin,
        "promote_lofo_and_hard_neg": promote_lofo,
        "common_std_seeds": common_std_seeds,
        "status": "SKIPPED_MISSING_MODELS",
    }

    if not common_std_seeds:
        payload["message"] = (
            f"Matching completed seeds for {primary_model} and {comparator_model} "
            f"under protocol '{protocol}' are not yet available."
        )
        return payload

    def _fpr_at_tau(df: pd.DataFrame) -> float:
        if "pred_at_tau" in df.columns:
            return float(np.mean(df["pred_at_tau"].to_numpy(dtype=np.float64)))
        if "tau_star" in df.columns:
            return float(
                np.mean(
                    df["logit"].to_numpy(dtype=np.float64)
                    > df["tau_star"].to_numpy(dtype=np.float64)
                )
            )
        raise ValueError("Prediction DataFrame missing 'pred_at_tau' and 'tau_star'.")

    def _tpr_at_tau(df: pd.DataFrame) -> float:
        y = df["label"].to_numpy(dtype=np.int64)
        mal_mask = y == 1
        if not np.any(mal_mask):
            return float("nan")
        preds = (
            df["pred_at_tau"].to_numpy(dtype=np.float64)
            if "pred_at_tau" in df.columns
            else (
                df["logit"].to_numpy(dtype=np.float64)
                > df["tau_star"].to_numpy(dtype=np.float64)
            ).astype(np.float64)
        )
        return float(np.mean(preds[mal_mask]))

    # Check if promoted LOFO composite endpoint is available
    endpoint_1_name = "T_double_ood_pr_auc"
    ep1_res: dict[str, Any] | None = None
    ni_res: dict[str, Any] | None = None
    notes: list[str] = []

    if promote_lofo:
        lofo_fold_records: dict[str, dict[int, dict[str, pd.DataFrame]]] = {}
        for fold in ("F2", "F4"):
            f_proto = f"lofo_{fold}"
            f_grouped = _group_by_model(evaluated_runs, protocol=f_proto)
            p_f = {r["seed"]: r for r in f_grouped.get(primary_model, [])}
            c_f = {r["seed"]: r for r in f_grouped.get(comparator_model, [])}
            c_seeds = sorted(set(p_f.keys()) & set(c_f.keys()))
            if c_seeds and all(
                "T_lofo" in p_f[s]["pred_dfs"] and "T_lofo" in c_f[s]["pred_dfs"] for s in c_seeds
            ):
                lofo_fold_records[fold] = {
                    s: {
                        "model_a": p_f[s]["pred_dfs"]["T_lofo"],
                        "model_b": c_f[s]["pred_dfs"]["T_lofo"],
                    }
                    for s in c_seeds
                }
        if set(lofo_fold_records.keys()) == {"F2", "F4"}:
            endpoint_1_name = "T_lofo_F2_F4_pr_auc"
            ep1_res = seed_averaged_delta_lofo_bootstrap(
                lofo_fold_records,
                metric_fn=None,
                n_resamples=n_resamples,
                seed=42,
                malicious_cluster_col=mal_col,
                benign_cluster_col=ben_col,
            )
            ni_res = seed_averaged_delta_lofo_bootstrap(
                lofo_fold_records,
                metric_fn=_tpr_at_tau,
                n_resamples=n_resamples,
                seed=43,
                malicious_cluster_col=mal_col,
                benign_cluster_col=ben_col,
            )
        else:
            notes.append(
                "Stage-0 promoted T_lofo, but matching F2/F4 runs were incomplete; "
                "falling back to T_double_ood PR-AUC."
            )

    if ep1_res is None and all(
        "T_double_ood" in prim_std[s]["pred_dfs"] and "T_double_ood" in comp_std[s]["pred_dfs"]
        for s in common_std_seeds
    ):
        ep1_records = {
            s: {
                "model_a": prim_std[s]["pred_dfs"]["T_double_ood"],
                "model_b": comp_std[s]["pred_dfs"]["T_double_ood"],
            }
            for s in common_std_seeds
        }
        ep1_res = seed_averaged_delta_cluster_bootstrap(
            ep1_records,
            metric_fn=None,
            n_resamples=n_resamples,
            seed=42,
            malicious_cluster_col=mal_col,
            benign_cluster_col=ben_col,
        )
        ni_res = seed_averaged_delta_cluster_bootstrap(
            ep1_records,
            metric_fn=_tpr_at_tau,
            n_resamples=n_resamples,
            seed=43,
            malicious_cluster_col=mal_col,
            benign_cluster_col=ben_col,
        )

    ep2_res: dict[str, Any] | None = None
    if all(
        "T_hard_neg" in prim_std[s]["pred_dfs"] and "T_hard_neg" in comp_std[s]["pred_dfs"]
        for s in common_std_seeds
    ):
        ep2_records = {
            s: {
                "model_a": prim_std[s]["pred_dfs"]["T_hard_neg"],
                "model_b": comp_std[s]["pred_dfs"]["T_hard_neg"],
            }
            for s in common_std_seeds
        }
        ep2_res = seed_averaged_delta_cluster_bootstrap(
            ep2_records,
            metric_fn=_fpr_at_tau,
            n_resamples=n_resamples,
            seed=44,
            malicious_cluster_col=mal_col,
            benign_cluster_col=ben_col,
        )

    p_map: dict[str, float] = {}
    if ep1_res is not None and math.isfinite(ep1_res["p_value"]):
        p_map[endpoint_1_name] = float(ep1_res["p_value"])
    if ep2_res is not None and math.isfinite(ep2_res["p_value"]):
        p_map["T_hard_neg_fpr_at_tau"] = float(ep2_res["p_value"])

    holm_res = holm_bonferroni(p_map, alpha=alpha) if p_map else {"alpha": alpha, "results": {}}
    ni_passed = (
        check_non_inferiority_tpr(ni_res["ci_low"], margin=ni_margin)
        if ni_res is not None
        else None
    )

    payload.update(
        {
            "status": "COMPLETED",
            "endpoint_1_name": endpoint_1_name,
            "endpoint_1": ep1_res,
            "endpoint_2_name": "T_hard_neg_fpr_at_tau",
            "endpoint_2": ep2_res,
            "endpoint_2_tpr_non_inferiority": {
                "margin": ni_margin,
                "passed": ni_passed,
                "bootstrap": ni_res,
            },
            "holm_bonferroni": holm_res,
            "notes": notes,
        }
    )
    return payload


def _significance_marker(
    model_id: str,
    confirmatory: dict[str, Any],
    endpoint_key: str,
) -> str:
    if model_id != confirmatory.get("primary_model"):
        return ""
    if confirmatory.get("status") != "COMPLETED":
        return ""
    res = confirmatory.get("holm_bonferroni", {}).get("results", {}).get(endpoint_key)
    if not res:
        return ""
    if res["reject"]:
        return " *"
    if res["raw_p"] < 0.05:
        return " †"
    return ""


def _render_main_ablation_md(
    grouped_std: dict[str, list[dict[str, Any]]],
    confirmatory: dict[str, Any],
) -> str:
    b2_runs = grouped_std.get("B2_BERT_Retrained", [])
    b2_dbl = _extract_metric_list(b2_runs, "T_double_ood", "pr_auc")
    b2_dbl_mean = float(np.mean(b2_dbl)) if b2_dbl else float("nan")
    ep1_key = str(confirmatory.get("endpoint_1_name", "T_double_ood_pr_auc"))

    lines = [
        "# Main 5-Row Controlled Ablation Table",
        "",
        "| Model ID | Seeds | T_unseen_tamper PR-AUC | T_unseen_domain PR-AUC | "
        "T_double_ood PR-AUC | Δ vs. B2_BERT_Retrained | T_double_ood TPR@τ* | "
        "T_hard_neg FPR@τ* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in _MAIN_MODELS:
        runs = grouped_std.get(model_id, [])
        if not runs:
            lines.append(f"| `{model_id}` | 0 | *pending* | *pending* | *pending* | — | — | — |")
            continue
        dbl_vals = _extract_metric_list(runs, "T_double_ood", "pr_auc")
        if model_id == "B2_BERT_Retrained" or not dbl_vals or not math.isfinite(b2_dbl_mean):
            delta_str = "ref" if model_id == "B2_BERT_Retrained" else "n/a"
        else:
            d = float(np.mean(dbl_vals)) - b2_dbl_mean
            marker = _significance_marker(model_id, confirmatory, ep1_key)
            delta_str = f"{d:+.4f}{marker}"

        hn_marker = _significance_marker(model_id, confirmatory, "T_hard_neg_fpr_at_tau")
        hn_str = _fmt_mean_std(_extract_metric_list(runs, "T_hard_neg", "overall_fpr"), pct=True)
        dbl_tpr = _fmt_mean_std(_extract_metric_list(runs, "T_double_ood", "tpr_at_tau"), pct=True)
        lines.append(
            f"| `{model_id}` | {len(runs)} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_tamper', 'pr_auc'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_domain', 'pr_auc'))} "
            f"| {_fmt_mean_std(dbl_vals)} "
            f"| {delta_str} "
            f"| {dbl_tpr} "
            f"| {hn_str}{hn_marker} |"
        )

    lines.extend(["", "*Holm-Bonferroni adjusted:* `*` reject at α=0.05; `†` raw p<0.05 only."])
    if confirmatory.get("status") == "COMPLETED":
        ep1 = confirmatory.get("endpoint_1")
        ep2 = confirmatory.get("endpoint_2")
        ni = confirmatory.get("endpoint_2_tpr_non_inferiority", {})
        lines.append("")
        lines.append("## Confirmatory Summary (`H2_Gated_Hybrid` vs. `B2_BERT_Retrained`)")
        if ep1:
            lines.append(
                f"- **Endpoint 1 (`{ep1_key}`):** Δ={ep1['point_delta']:+.4f} "
                f"[95% CI {ep1['ci_low']:+.4f}, {ep1['ci_high']:+.4f}], "
                f"p={ep1['p_value']:.4f}, wins={ep1['wins']}/{ep1['n_seeds']}"
            )
        if ep2:
            lines.append(
                f"- **Endpoint 2 (`T_hard_neg_fpr_at_tau`):** Δ={ep2['point_delta']:+.4f} "
                f"[95% CI {ep2['ci_low']:+.4f}, {ep2['ci_high']:+.4f}], "
                f"p={ep2['p_value']:.4f}"
            )
        if ni.get("bootstrap"):
            b = ni["bootstrap"]
            lines.append(
                f"- **NI Gate (`TPR@τ*`, margin={ni['margin']:+.2f}):** "
                f"Δ={b['point_delta']:+.4f} [95% CI {b['ci_low']:+.4f}, {b['ci_high']:+.4f}] "
                f"→ **{'PASS' if ni['passed'] else 'FAIL'}**"
            )
    else:
        lines.extend(
            [
                "",
                f"> Confirmatory test status: `{confirmatory.get('status')}` — "
                f"{confirmatory.get('message', '')}",
            ]
        )
    return "\n".join(lines) + "\n"


def _render_component_ablation_md(grouped_std: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Descriptive Single-Factor Component Ladder (`H1 → A1 → A2 → A3 → H2`)",
        "",
        "| Model ID | Seeds | T_unseen_tamper PR-AUC | T_unseen_domain PR-AUC | "
        "T_double_ood PR-AUC | Δ vs. Prev | T_double_ood Recall@1%FPR | T_hard_neg FPR@τ* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    prev_mean: float | None = None
    for model_id in _COMPONENT_MODELS:
        runs = grouped_std.get(model_id, [])
        if not runs:
            lines.append(f"| `{model_id}` | 0 | *pending* | *pending* | *pending* | — | — | — |")
            continue
        dbl_vals = _extract_metric_list(runs, "T_double_ood", "pr_auc")
        cur_mean = float(np.mean(dbl_vals)) if dbl_vals else float("nan")
        if prev_mean is None or not math.isfinite(cur_mean) or not math.isfinite(prev_mean):
            delta_str = "ref" if prev_mean is None else "n/a"
        else:
            delta_str = f"{cur_mean - prev_mean:+.4f}"
        if math.isfinite(cur_mean):
            prev_mean = cur_mean

        dbl_rec = _fmt_mean_std(
            _extract_metric_list(runs, "T_double_ood", "recall_at_fpr_010"), pct=True
        )
        hn_fpr = _fmt_mean_std(_extract_metric_list(runs, "T_hard_neg", "overall_fpr"), pct=True)
        lines.append(
            f"| `{model_id}` | {len(runs)} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_tamper', 'pr_auc'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_domain', 'pr_auc'))} "
            f"| {_fmt_mean_std(dbl_vals)} "
            f"| {delta_str} "
            f"| {dbl_rec} "
            f"| {hn_fpr} |"
        )
    return "\n".join(lines) + "\n"


def _render_lofo_breakdown_md(evaluated_runs: list[dict[str, Any]]) -> str:
    lines = [
        "# Leave-One-Family-Out (LOFO) Breakdown",
        "",
        "| Fold | Model ID | Seeds | T_lofo PR-AUC | T_lofo ROC-AUC | "
        "T_lofo Recall@1%FPR | T_lofo TPR@τ* | T_lofo FPR@τ* |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    found_any = False
    for fold in ("F1", "F2", "F4"):
        grouped = _group_by_model(evaluated_runs, protocol=f"lofo_{fold}")
        for model_id in sorted(grouped.keys()):
            runs = grouped[model_id]
            found_any = True
            lofo_rec = _fmt_mean_std(
                _extract_metric_list(runs, "T_lofo", "recall_at_fpr_010"), pct=True
            )
            lines.append(
                f"| `{fold}` | `{model_id}` | {len(runs)} "
                f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_lofo', 'pr_auc'))} "
                f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_lofo', 'roc_auc'))} "
                f"| {lofo_rec} "
                f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_lofo', 'tpr_at_tau'), pct=True)} "
                f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_lofo', 'fpr_at_tau'), pct=True)} |"
            )
    if not found_any:
        lines.append("| — | *(no completed LOFO runs)* | 0 | — | — | — | — | — |")
    return "\n".join(lines) + "\n"


def _render_controls_appendix_md(grouped_std: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Fairness Controls & Lightweight Baselines Appendix",
        "",
        "| Model ID | Seeds | T_unseen_tamper PR-AUC | T_unseen_domain PR-AUC | "
        "T_double_ood PR-AUC | T_double_ood ECE | T_double_ood Brier | T_hard_neg FPR@τ* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in _CONTROL_MODELS:
        runs = grouped_std.get(model_id, [])
        if not runs:
            lines.append(f"| `{model_id}` | 0 | *pending* | *pending* | *pending* | — | — | — |")
            continue
        hn_fpr = _fmt_mean_std(_extract_metric_list(runs, "T_hard_neg", "overall_fpr"), pct=True)
        lines.append(
            f"| `{model_id}` | {len(runs)} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_tamper', 'pr_auc'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_unseen_domain', 'pr_auc'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_double_ood', 'pr_auc'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_double_ood', 'ece'))} "
            f"| {_fmt_mean_std(_extract_metric_list(runs, 'T_double_ood', 'brier'))} "
            f"| {hn_fpr} |"
        )
    c3_runs = grouped_std.get("C3_LateFusion_Stack", [])
    if c3_runs:
        lines.extend(["", "## `C3_LateFusion_Stack` Fitted Weights (`D_val`)"])
        for r in c3_runs:
            st = r.get("stack", {})
            lines.append(
                f"- seed `{r['seed']}`: w1={st.get('w1', float('nan')):.4f}, "
                f"w2={st.get('w2', float('nan')):.4f}, b={st.get('b', float('nan')):.4f} "
                f"(OOF PR-AUC={st.get('oof_pr_auc', float('nan')):.4f})"
            )
    return "\n".join(lines) + "\n"


def _render_zero_overlap_audit_md(
    grouped_std: dict[str, list[dict[str, Any]]],
    *,
    has_train_hashes: bool,
) -> str:
    lines = [
        "# Symmetric Zero-Overlap (`norm_hash` ∉ `D_train`) Audit",
        "",
    ]
    if not has_train_hashes:
        lines.append("`D_train.parquet` not found; zero-overlap audit skipped.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Model ID | Split | Seeds | Overlap Rows Dropped | Metric (Full) | "
            "Metric (Zero-Overlap) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for model_id in sorted(grouped_std.keys()):
        runs = grouped_std[model_id]
        for split in _STD_TEST_SPLITS:
            key = "overall_fpr" if split == "T_hard_neg" else "pr_auc"
            pct = split == "T_hard_neg"
            full_vals = _extract_metric_list(runs, split, key, source="metrics")
            zo_vals = _extract_metric_list(runs, split, key, source="zero_overlap")
            dropped = _extract_metric_list(runs, split, "n_overlap_dropped", source="zero_overlap")
            if not zo_vals:
                continue
            drop_str = f"{int(round(float(np.mean(dropped))))}" if dropped else "0"
            lines.append(
                f"| `{model_id}` | `{split}` | {len(zo_vals)} | {drop_str} "
                f"| {_fmt_mean_std(full_vals, pct=pct)} | {_fmt_mean_std(zo_vals, pct=pct)} |"
            )
    return "\n".join(lines) + "\n"


def run_full_evaluation(
    cfg: Any,
    *,
    protocol: str = "std",
    allow_mixed_hashes: bool = False,
) -> dict[str, Any]:
    """Run Step 5 evaluation over completed runs and write all tables, CSV, and JSON."""
    runs_dir = Path(cfg.paths.runs_dir)
    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    discovered = _discover_completed_runs(runs_dir, protocol=protocol)
    if not discovered:
        raise RuntimeError(
            f"No COMPLETED runs found in {runs_dir} for protocol='{protocol}' or 'lofo_F*'."
        )

    provenance_report = _check_provenance_consistency(
        discovered,
        allow_mixed_hashes=allow_mixed_hashes,
    )

    val_fpr_target = float(cfg.evaluation.get("val_fpr_target", 0.01))
    matched_fpr_targets = tuple(
        float(t) for t in cfg.evaluation.get("matched_fpr_targets", [0.005, 0.01])
    )
    platt_folds = int(cfg.evaluation.get("platt_oof_diagnostic_folds", 5))

    train_hash_cache: dict[str, set[str] | None] = {}
    evaluated_runs: list[dict[str, Any]] = []
    tamper_frames: list[pd.DataFrame] = []

    for run in discovered:
        proto = run["protocol"]
        if proto not in train_hash_cache:
            train_hash_cache[proto] = _load_train_norm_hashes(cfg, proto)
        ev = _evaluate_run_from_parquets(
            run,
            val_fpr_target=val_fpr_target,
            matched_fpr_targets=matched_fpr_targets,
            platt_folds=platt_folds,
            train_norm_hashes=train_hash_cache[proto],
        )
        if ev is not None:
            evaluated_runs.append(ev)
            tamper_frames.extend(ev["tamper_frames"])

    c3_runs = _fit_c3_late_fusion_runs(
        evaluated_runs,
        protocol=protocol,
        val_fpr_target=val_fpr_target,
        matched_fpr_targets=matched_fpr_targets,
        platt_folds=platt_folds,
        train_norm_hashes=train_hash_cache.get(protocol),
    )
    evaluated_runs.extend(c3_runs)

    grouped_std = _group_by_model(evaluated_runs, protocol=protocol)
    confirmatory = _run_confirmatory_analysis(evaluated_runs, cfg, protocol=protocol)
    confirmatory["provenance"] = provenance_report

    # Write all outputs
    outputs: dict[str, str] = {}
    main_md_path = results_dir / "main_ablation.md"
    main_md_path.write_text(
        _render_main_ablation_md(grouped_std, confirmatory),
        encoding="utf-8",
    )
    outputs["main_ablation_md"] = str(main_md_path)

    comp_md_path = results_dir / "component_ablation.md"
    comp_md_path.write_text(_render_component_ablation_md(grouped_std), encoding="utf-8")
    outputs["component_ablation_md"] = str(comp_md_path)

    lofo_md_path = results_dir / "lofo_breakdown.md"
    lofo_md_path.write_text(_render_lofo_breakdown_md(evaluated_runs), encoding="utf-8")
    outputs["lofo_breakdown_md"] = str(lofo_md_path)

    ctrl_md_path = results_dir / "controls_appendix.md"
    ctrl_md_path.write_text(_render_controls_appendix_md(grouped_std), encoding="utf-8")
    outputs["controls_appendix_md"] = str(ctrl_md_path)

    zo_md_path = results_dir / "zero_overlap_audit.md"
    zo_md_path.write_text(
        _render_zero_overlap_audit_md(
            grouped_std,
            has_train_hashes=train_hash_cache.get(protocol) is not None,
        ),
        encoding="utf-8",
    )
    outputs["zero_overlap_audit_md"] = str(zo_md_path)

    conf_json_path = results_dir / "confirmatory_stats.json"
    atomic_write_json(conf_json_path, confirmatory)
    outputs["confirmatory_stats_json"] = str(conf_json_path)

    tamper_csv_path = results_dir / "per_tamper_breakdown.csv"
    if tamper_frames:
        combined = pd.concat(tamper_frames, ignore_index=True)
        combined.to_csv(tamper_csv_path, index=False)
    else:
        pd.DataFrame(
            columns=[
                "protocol",
                "model_id",
                "seed",
                "split",
                "group_type",
                "group_value",
                "n_attacks",
                "recall_at_tau",
                "recall_at_fpr_010",
            ]
        ).to_csv(tamper_csv_path, index=False)
    outputs["per_tamper_breakdown_csv"] = str(tamper_csv_path)

    return {
        "protocol": protocol,
        "runs_evaluated": len(evaluated_runs),
        "models_std": sorted(grouped_std.keys()),
        "c3_synthesized_seeds": [r["seed"] for r in c3_runs],
        "provenance": provenance_report,
        "confirmatory_status": confirmatory["status"],
        "outputs": outputs,
    }


__all__ = ["run_full_evaluation"]
