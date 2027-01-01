"""Active statistical bootstrap, Holm-Bonferroni, NI gate, and Platt tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from sqli_fusion.evaluation.bootstrap import (
    check_non_inferiority_tpr,
    holm_bonferroni,
    seed_averaged_delta_cluster_bootstrap,
    seed_averaged_delta_lofo_bootstrap,
)
from sqli_fusion.evaluation.calibration import fit_platt_calibrator


def test_seed_averaged_delta_bootstrap_averages_diffs_not_logits() -> None:
    """Prove bootstrap averages per-seed metric deltas (NOT logits) and handles empty clusters."""
    labels = np.array([1, 1, 0, 0, 1, 0], dtype=np.int64)
    # Constructed example where averaging logits yields delta(AP) = 0.0,
    # whereas averaging per-seed AP deltas yields strictly negative delta(AP).
    # Seed 42: A has AP=1.0, B has AP=0.75 -> delta=+0.25
    # Seed 1337: A ranks 1 neg above all positives (AP~0.50), B has AP=1.0 -> delta<0
    logits_a_42 = np.array([10.0, 10.0, -10.0, -10.0, 10.0, -10.0])
    logits_b_42 = np.array([5.0, 5.0, 6.0, -5.0, 4.0, -5.0])

    logits_a_1337 = np.array([-10.0, -10.0, 10.0, 10.0, -10.0, 10.0])
    logits_b_1337 = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])

    # Verify mean logits for A are constant (0.0 -> AP=0.5), distinct from per-seed AP mean.
    mean_ap_diff = 0.5 * (
        (
            average_precision_score(labels, logits_a_42)
            - average_precision_score(labels, logits_b_42)
        )
        + (
            average_precision_score(labels, logits_a_1337)
            - average_precision_score(labels, logits_b_1337)
        )
    )
    logit_avg_diff = average_precision_score(
        labels, 0.5 * (logits_a_42 + logits_a_1337)
    ) - average_precision_score(labels, 0.5 * (logits_b_42 + logits_b_1337))
    assert mean_ap_diff != pytest.approx(logit_avg_diff, abs=1e-2)

    def _make_df(logits: np.ndarray, *, with_empty_clusters: bool = False) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": labels,
                "logit": logits,
                "attack_id": ["a1", "a1", "", None, "a2", ""]
                if with_empty_clusters
                else ["a1", "a1", "b1", "b1", "a2", "b2"],
                "query_template_id": [None, "", "", np.nan, "", "q1"]
                if with_empty_clusters
                else ["q1", "q1", "q2", "q2", "q3", "q3"],
            }
        )

    per_seed = {
        42: {"model_a": _make_df(logits_a_42), "model_b": _make_df(logits_b_42)},
        1337: {"model_a": _make_df(logits_a_1337), "model_b": _make_df(logits_b_1337)},
    }
    res = seed_averaged_delta_cluster_bootstrap(per_seed, n_resamples=200, seed=123)
    assert res["point_delta"] == pytest.approx(mean_ap_diff, abs=1e-12)
    assert res["point_delta"] != pytest.approx(logit_avg_diff, abs=1e-2)
    assert res["wins"] == 1
    assert res["n_seeds"] == 2
    assert 0.0 <= res["p_value"] <= 1.0
    assert res["ci_low"] <= res["ci_high"]

    # Hard-negative slice with singleton empty / None / NaN cluster IDs.
    hn_records = {
        42: {
            "model_a": _make_df(np.array([2.0, 1.0, 0.5, 0.1, 0.2, 0.0]), with_empty_clusters=True),
            "model_b": _make_df(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]), with_empty_clusters=True),
        },
        1337: {
            "model_a": _make_df(np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0]), with_empty_clusters=True),
            "model_b": _make_df(np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]), with_empty_clusters=True),
        },
    }
    hn_res = seed_averaged_delta_cluster_bootstrap(
        hn_records,
        metric_fn=lambda df: float(np.mean(df["logit"].to_numpy(dtype=np.float64) > 0.3)),
        n_resamples=100,
        seed=9,
    )
    assert math.isfinite(hn_res["point_delta"])
    assert 0.0 <= hn_res["p_value"] <= 1.0


def test_seed_averaged_delta_lofo_bootstrap() -> None:
    """Verify composite LOFO bootstrap equals 0.5 * (delta_F2 + delta_F4)."""
    labels = np.array([1, 1, 0, 0, 1, 0], dtype=np.int64)

    def _df(logits: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "label": labels,
                "logit": np.asarray(logits, dtype=np.float64),
                "attack_id": ["a1", "a1", "", "", "a2", ""],
                "query_template_id": ["", "", "q1", "q2", "", "q3"],
            }
        )

    f2_records = {
        42: {"model_a": _df([4, 3, -3, -2, 2, -1]), "model_b": _df([1, 2, 0, -1, 0, 1])},
        1337: {"model_a": _df([5, 2, -4, -1, 3, -2]), "model_b": _df([0, 1, 2, -1, 1, 0])},
    }
    f4_records = {
        42: {"model_a": _df([1, 0, 2, -1, 1, -2]), "model_b": _df([3, 4, -2, -3, 2, -1])},
        1337: {"model_a": _df([3, 2, -1, -2, 2, -1]), "model_b": _df([2, 1, -1, -2, 1, -1])},
    }

    res = seed_averaged_delta_lofo_bootstrap(
        {"F2": f2_records, "F4": f4_records},
        n_resamples=150,
        seed=42,
    )
    assert res["folds"] == ["F2", "F4"]
    expected_point = 0.5 * (
        res["per_fold"]["F2"]["point_delta"] + res["per_fold"]["F4"]["point_delta"]
    )
    assert res["point_delta"] == pytest.approx(expected_point, abs=1e-12)
    assert 0.0 <= res["p_value"] <= 1.0
    assert res["ci_low"] <= res["ci_high"]
    assert set(res["per_seed_deltas"].keys()) == {42, 1337}


def test_holm_bonferroni_and_non_inferiority_gate() -> None:
    """Verify exact Holm step-down adjusted p-values, monotonicity, and NI boundary."""
    raw = {"ep1": 0.01, "ep2": 0.04, "ep3": 0.03}
    out = holm_bonferroni(raw, alpha=0.05)
    r = out["results"]
    assert r["ep1"]["rank"] == 1
    assert r["ep1"]["adjusted_p"] == pytest.approx(0.03)
    assert r["ep1"]["reject"] is True
    assert r["ep3"]["rank"] == 2
    assert r["ep3"]["adjusted_p"] == pytest.approx(0.06)
    assert r["ep3"]["reject"] is False
    assert r["ep2"]["rank"] == 3
    assert r["ep2"]["adjusted_p"] == pytest.approx(0.06)
    assert r["ep2"]["reject"] is False

    # Enforce monotonicity even when (m - idx) * raw_p dips below prior adjusted p.
    mono = holm_bonferroni({"a": 0.02, "b": 0.025}, alpha=0.05)["results"]
    assert mono["a"]["adjusted_p"] == pytest.approx(0.04)
    assert mono["b"]["adjusted_p"] == pytest.approx(0.04)
    assert mono["a"]["adjusted_p"] <= mono["b"]["adjusted_p"]

    assert check_non_inferiority_tpr(-0.01) is True
    assert check_non_inferiority_tpr(-0.0101) is False
    assert check_non_inferiority_tpr(float("nan")) is False


def test_platt_scaling_final_fit_uses_full_val() -> None:
    """Verify OOF diagnostic runs and final (a, b) matches a direct fit on 100% of D_val."""
    rng = np.random.default_rng(7)
    val_labels = np.array([0] * 25 + [1] * 25, dtype=np.int64)
    val_logits = np.where(val_labels == 1, 1.8, -1.5) + rng.normal(0.0, 0.7, size=50)

    res = fit_platt_calibrator(val_logits, val_labels, diagnostic_folds=5, seed=42)
    assert res["diagnostic_folds"] == 5
    assert res["n_val"] == 50
    assert math.isfinite(res["oof_ece"])
    assert math.isfinite(res["oof_brier"])

    direct = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    direct.fit(val_logits.reshape(-1, 1), val_labels)
    assert res["a"] == pytest.approx(float(direct.coef_[0, 0]), rel=1e-9, abs=1e-9)
    assert res["b"] == pytest.approx(float(direct.intercept_[0]), rel=1e-9, abs=1e-9)
