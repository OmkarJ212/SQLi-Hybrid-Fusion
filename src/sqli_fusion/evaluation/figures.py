"""Exploratory diagnostic figure rendering: Fig. 1 and Fig. 2 (Step 6)."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sqli_fusion.provenance import read_json

logger = logging.getLogger(__name__)

# Colorblind-safe Okabe-Ito-inspired palette
_MODEL_COLORS: dict[str, str] = {
    "B0b_CharTFIDF_LR": "#7F8C8D",
    "B1_Lexical_Only": "#E69F00",
    "C2_B1_LightGBM": "#CC79A7",
    "B2_BERT_Retrained": "#56B4E9",
    "H1_Symmetric_Concat": "#009E73",
    "H2_Gated_Hybrid": "#0072B2",
    "A3_Gate_ModDrop_Aux": "#D55E00",
}
_PREFERRED_MODEL_ORDER = [
    "B0b_CharTFIDF_LR",
    "B1_Lexical_Only",
    "C2_B1_LightGBM",
    "B2_BERT_Retrained",
    "H1_Symmetric_Concat",
    "H2_Gated_Hybrid",
]
_STRATA_ORDER = [
    "Plain/Un-tampered",
    "Obfuscated SQLi",
    "XSS H1",
    "HTTP H2",
    "English H3",
]


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)


def _parse_lofo_markdown(lofo_md_path: Path) -> pd.DataFrame:
    """Parse results/lofo_breakdown.md table rows into a tidy DataFrame."""
    if not lofo_md_path.is_file():
        return pd.DataFrame(columns=["fold", "model_id", "pr_auc"])
    rows: list[dict[str, Any]] = []
    for raw_line in lofo_md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or line.startswith("| Fold") or line.startswith("|---"):
            continue
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        fold, model_id, _seeds, pr_text = cells[0], cells[1], cells[2], cells[3]
        if fold in {"", "—"} or model_id.startswith("*("):
            continue
        num_match = re.search(r"([0-9]+\.[0-9]+)", pr_text)
        if not num_match:
            continue
        rows.append({"fold": fold, "model_id": model_id, "pr_auc": float(num_match.group(1))})
    return pd.DataFrame(rows, columns=["fold", "model_id", "pr_auc"])


def _ordered_models(models: list[str]) -> list[str]:
    known = [m for m in _PREFERRED_MODEL_ORDER if m in models]
    extras = sorted(m for m in models if m not in _PREFERRED_MODEL_ORDER)
    return known + extras


def render_fig1_per_family_lofo(results_dir: Path, out_path: Path) -> Path:
    """Render grouped per-tamper-family recall & LOFO PR-AUC bar chart (300 dpi)."""
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "per_tamper_breakdown.csv"
    source_label = "per_tamper_breakdown.csv"
    if not csv_path.is_file():
        fallback = results_dir / "stage0_per_tamper.csv"
        if not fallback.is_file():
            raise FileNotFoundError(
                f"Neither {csv_path} nor {fallback} exists in {results_dir}."
            )
        csv_path = fallback
        source_label = "stage0_per_tamper.csv"

    df = pd.read_csv(csv_path)
    if "group_type" in df.columns:
        fam_df = df.loc[df["group_type"] == "tamper_family"].copy()
    else:
        fam_df = df.copy()

    metric_col = "recall_at_fpr_010" if "recall_at_fpr_010" in fam_df.columns else "recall_at_tau"
    if fam_df.empty:
        raise ValueError(f"No tamper_family rows available in {csv_path}.")

    if "split" in fam_df.columns and (fam_df["split"] == "T_unseen_tamper").any():
        fam_df = fam_df.loc[fam_df["split"] == "T_unseen_tamper"].copy()

    fam_agg = (
        fam_df.groupby(["group_value", "model_id"], as_index=False)[metric_col]
        .mean()
        .dropna(subset=[metric_col])
    )
    lofo_df = _parse_lofo_markdown(results_dir / "lofo_breakdown.md")

    has_lofo = not lofo_df.empty
    n_cols = 2 if has_lofo else 1
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(11.5 if has_lofo else 7.8, 4.6),
        gridspec_kw={"width_ratios": [1.35, 1.0]} if has_lofo else None,
    )
    ax_fam = axes[0] if has_lofo else axes

    families = sorted(fam_agg["group_value"].astype(str).unique().tolist())
    models_fam = _ordered_models(fam_agg["model_id"].astype(str).unique().tolist())
    x = np.arange(len(families), dtype=np.float64)
    width = min(0.8 / max(1, len(models_fam)), 0.24)
    offsets = (np.arange(len(models_fam)) - (len(models_fam) - 1) / 2.0) * width

    for idx, model_id in enumerate(models_fam):
        sub = fam_agg.loc[fam_agg["model_id"] == model_id].set_index("group_value")
        vals = [float(sub.loc[f, metric_col]) if f in sub.index else np.nan for f in families]
        color = _MODEL_COLORS.get(model_id, plt.cm.tab10(idx % 10))
        ax_fam.bar(
            x + offsets[idx],
            vals,
            width=width * 0.92,
            label=model_id,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )

    ax_fam.set_xticks(x)
    ax_fam.set_xticklabels([f.replace("_", "\n") for f in families], fontsize=8.5)
    y_label = "Recall @ 1% FPR" if metric_col == "recall_at_fpr_010" else "Recall @ τ*"
    ax_fam.set_ylabel(y_label, fontsize=10)
    ax_fam.set_title("Per-Tamper-Family Recall", fontsize=11, fontweight="bold")
    ymin = float(np.nanmin(fam_agg[metric_col].to_numpy(dtype=np.float64)))
    ax_fam.set_ylim(max(0.0, min(0.8, ymin - 0.05)), 1.02)
    _style_axis(ax_fam)

    if has_lofo:
        ax_lofo = axes[1]
        folds = sorted(lofo_df["fold"].astype(str).unique().tolist())
        models_lofo = _ordered_models(lofo_df["model_id"].astype(str).unique().tolist())
        xl = np.arange(len(folds), dtype=np.float64)
        wl = min(0.8 / max(1, len(models_lofo)), 0.24)
        off_l = (np.arange(len(models_lofo)) - (len(models_lofo) - 1) / 2.0) * wl
        for idx, model_id in enumerate(models_lofo):
            sub = lofo_df.loc[lofo_df["model_id"] == model_id].set_index("fold")
            vals = [float(sub.loc[f, "pr_auc"]) if f in sub.index else np.nan for f in folds]
            color = _MODEL_COLORS.get(model_id, plt.cm.tab10(idx % 10))
            ax_lofo.bar(
                xl + off_l[idx],
                vals,
                width=wl * 0.92,
                label=model_id,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
        ax_lofo.set_xticks(xl)
        ax_lofo.set_xticklabels(folds, fontsize=9.5)
        ax_lofo.set_ylabel("PR-AUC", fontsize=10)
        ax_lofo.set_title("LOFO Generalization (PR-AUC)", fontsize=11, fontweight="bold")
        ymin_l = float(np.nanmin(lofo_df["pr_auc"].to_numpy(dtype=np.float64)))
        ax_lofo.set_ylim(max(0.0, min(0.85, ymin_l - 0.05)), 1.01)
        _style_axis(ax_lofo)

    handles, labels = ax_fam.get_legend_handles_labels()
    if has_lofo:
        h2, l2 = axes[1].get_legend_handles_labels()
        for h, lab in zip(h2, l2, strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 4),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        f"Tamper Family & LOFO Diagnostics ({source_label})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _clean_gate_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def render_fig2_gate_activations(
    h2_gates: Mapping[str, Any],
    a3_unreg_gates: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Render side-by-side regularized H2 vs. unregularized A3 gate distributions (300 dpi)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    present = set(h2_gates.keys()) | set(a3_unreg_gates.keys())
    strata = [s for s in _STRATA_ORDER if s in present] + sorted(
        s for s in present if s not in _STRATA_ORDER
    )
    if not strata:
        raise ValueError("h2_gates and a3_unreg_gates must contain at least one stratum.")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    panels = [
        (axes[0], h2_gates, "H2_Gated_Hybrid (λ_gate = 0.05)", _MODEL_COLORS["H2_Gated_Hybrid"]),
        (
            axes[1],
            a3_unreg_gates,
            "A3_Gate_ModDrop_Aux (λ_gate = 0.0)",
            _MODEL_COLORS["A3_Gate_ModDrop_Aux"],
        ),
    ]

    for ax, gate_map, title, color in panels:
        positions = np.arange(len(strata), dtype=np.float64)
        for i, stratum in enumerate(strata):
            raw = gate_map.get(stratum)
            if raw is None:
                continue
            arr = _clean_gate_array(raw)
            if arr.size == 0:
                continue
            if arr.size >= 2 and float(np.std(arr)) > 1e-12:
                parts = ax.violinplot(
                    [arr],
                    positions=[i],
                    widths=0.62,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                )
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.32)
            # Inner box/IQR summary
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            ax.plot([i, i], [q25, q75], color="#222222", linewidth=3.0, zorder=3)
            ax.scatter([i], [q50], color="white", edgecolor="#222222", s=26, zorder=4)
            # Mean marker + label
            mean_val = float(np.mean(arr))
            ax.scatter([i], [mean_val], marker="D", color=color, edgecolor="black", s=44, zorder=5)
            ax.text(
                i,
                min(0.985, mean_val + 0.045),
                f"{mean_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#222222",
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([s.replace(" ", "\n") for s in strata], fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(-0.02, 1.06)
        ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        _style_axis(ax)

    axes[0].set_ylabel("Mean Convex Gate Weight (g)", fontsize=10)
    fig.suptitle(
        "Per-Stratum Gate Activations: Regularized (H2) vs. Unregularized (A3)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_model_gates_by_stratum(runs_dir: Path, model_id: str) -> dict[str, np.ndarray] | None:
    """Aggregate per-stratum gate_mean values across completed std runs for ``model_id``."""
    if not runs_dir.is_dir():
        return None
    buckets: dict[str, list[np.ndarray]] = {}
    found_any = False

    for status_path in sorted(runs_dir.glob(f"std__{model_id}__seed*/status.json")):
        status = read_json(status_path)
        if status.get("state") != "COMPLETED":
            continue
        preds_dir = status_path.parent / "predictions"
        for split_name in ("T_unseen_tamper", "T_double_ood", "T_hard_neg"):
            pq = preds_dir / f"{split_name}.parquet"
            if not pq.is_file():
                continue
            df = pd.read_parquet(pq)
            if "gate_mean" not in df.columns:
                continue
            gates = df["gate_mean"].to_numpy(dtype=np.float64)
            if split_name == "T_hard_neg":
                stratum_col = "stratum" if "stratum" in df.columns else "domain"
                strata_vals = df[stratum_col].astype(str)
                for raw_key, label in (
                    ("H1_xss", "XSS H1"),
                    ("H2_http", "HTTP H2"),
                    ("H3_english", "English H3"),
                ):
                    mask = strata_vals.str.lower().str.contains(raw_key.split("_")[1], na=False)
                    if mask.any():
                        buckets.setdefault(label, []).append(gates[mask.to_numpy()])
                        found_any = True
            else:
                labels = df["label"].to_numpy(dtype=np.int64)
                tamper_col = (
                    df["tamper_method"].astype(str).str.lower()
                    if "tamper_method" in df.columns
                    else pd.Series(["none"] * len(df))
                )
                is_plain = (labels == 0) | tamper_col.isin({"", "none", "nan"})
                is_obf = (labels == 1) & (~tamper_col.isin({"", "none", "nan"}))
                if is_plain.any():
                    buckets.setdefault("Plain/Un-tampered", []).append(
                        gates[np.asarray(is_plain, dtype=bool)]
                    )
                    found_any = True
                if is_obf.any():
                    buckets.setdefault("Obfuscated SQLi", []).append(
                        gates[np.asarray(is_obf, dtype=bool)]
                    )
                    found_any = True

    if not found_any:
        return None
    return {k: np.concatenate(v) for k, v in buckets.items() if v}


def generate_all_figures(cfg: Any) -> dict[str, str]:
    """Generate Fig. 1 and (when H2/A3 gate logs exist) Fig. 2."""
    results_dir = Path(cfg.paths.results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_cfg = cfg.evaluation.get("figures", {})
    fig1_name = str(fig_cfg.get("fig1", "fig1_per_tamper_family_lofo.png"))
    fig2_name = str(fig_cfg.get("fig2", "fig2_gate_activations_reg_vs_unreg.png"))

    rendered: dict[str, str] = {}

    if (results_dir / "per_tamper_breakdown.csv").is_file() or (
        results_dir / "stage0_per_tamper.csv"
    ).is_file():
        out1 = render_fig1_per_family_lofo(results_dir, fig_dir / fig1_name)
        rendered["fig1"] = str(out1)
    else:
        logger.warning("Skipping Fig. 1: no per_tamper_breakdown.csv or stage0_per_tamper.csv.")

    runs_dir = Path(cfg.paths.runs_dir)
    h2_gates = _extract_model_gates_by_stratum(runs_dir, "H2_Gated_Hybrid")
    a3_gates = _extract_model_gates_by_stratum(runs_dir, "A3_Gate_ModDrop_Aux")
    if h2_gates is not None and a3_gates is not None:
        out2 = render_fig2_gate_activations(h2_gates, a3_gates, fig_dir / fig2_name)
        rendered["fig2"] = str(out2)
    else:
        logger.warning(
            "Skipping Fig. 2: completed gate_mean predictions missing for "
            "H2_Gated_Hybrid (%s) or A3_Gate_ModDrop_Aux (%s).",
            h2_gates is not None,
            a3_gates is not None,
        )

    return rendered


__all__ = [
    "generate_all_figures",
    "render_fig1_per_family_lofo",
    "render_fig2_gate_activations",
]
