"""Deterministic unit & synthetic end-to-end tests for Step 2 / Stage-0 Probe."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from sqli_fusion.cli import main as cli_main
from sqli_fusion.config import PathsConfig, load_config
from sqli_fusion.data.preprocess import canonicalize_payload
from sqli_fusion.evaluation.calibration import fit_platt_calibrator, select_threshold_at_fpr
from sqli_fusion.evaluation.metrics import (
    compute_hard_neg_metrics,
    compute_per_tamper_breakdown,
    compute_slice_metrics,
)
from sqli_fusion.features.lexical import extract_block_b_and_c, extract_oof_lexical_features
from sqli_fusion.features.lexicons import (
    AC_CATEGORIES,
    AC_PATTERNS,
    FORBIDDEN_XSS_TOKENS,
    V_HTTP,
    V_OVR,
    V_SQL,
    build_aho_corasick_automaton,
    scan_ac_patterns,
)
from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM, FEATURE_NAMES
from sqli_fusion.models.architectures import LexicalOnlyNet
from sqli_fusion.models.components import ElementwiseAffine, LexicalResidualMLP
from sqli_fusion.training.probe_runner import evaluate_stage0_gate, run_stage0_probe


def _count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def test_lexicon_and_ac_counts_and_zero_xss() -> None:
    """Verify exact static lexicon sizes, AC category counts, weights, and zero XSS tokens."""
    assert len(V_SQL) == 140
    assert len(V_HTTP) == 85
    assert len(V_OVR) == 16

    assert V_SQL.isdisjoint(V_HTTP)
    assert V_SQL.isdisjoint(V_OVR)
    assert V_HTTP.isdisjoint(V_OVR)

    expected_counts = {"C1": 35, "C2": 40, "C3": 35, "C4": 35, "C5": 30}
    assert tuple(AC_PATTERNS.keys()) == AC_CATEGORIES
    all_ac_patterns: set[str] = set()
    for cat, exp_n in expected_counts.items():
        cat_map = AC_PATTERNS[cat]
        assert len(cat_map) == exp_n
        for pat, weight in cat_map.items():
            assert weight in {1.0, 2.0, 3.0}
            assert pat == pat.lower()
            assert " " not in pat
            assert pat not in all_ac_patterns, f"Duplicate AC pattern: {pat!r}"
            all_ac_patterns.add(pat)

    assert len(all_ac_patterns) == 35 + 40 + 35 + 35 + 30 == 175
    assert V_SQL.isdisjoint(FORBIDDEN_XSS_TOKENS)
    assert V_HTTP.isdisjoint(FORBIDDEN_XSS_TOKENS)
    assert V_OVR.isdisjoint(FORBIDDEN_XSS_TOKENS)
    assert all_ac_patterns.isdisjoint(FORBIDDEN_XSS_TOKENS)


def test_ac_alpha_only_boundary_check() -> None:
    """Verify alpha-only boundary rejects English substrings while matching SQL tampers."""
    automaton = build_aho_corasick_automaton()

    # Embedded English words must not trigger short alphabetic SQL keywords
    reunion_hits = scan_ac_patterns("reunion", automaton)
    reunion_pats = {pat for cat_hits in reunion_hits.values() for pat, _ in cat_hits}
    assert "union" not in reunion_pats
    assert reunion_hits["C1"] == []

    selection_hits = scan_ac_patterns("selection", automaton)
    selection_pats = {pat for cat_hits in selection_hits.values() for pat, _ in cat_hits}
    assert "select" not in selection_pats
    assert selection_hits["C1"] == []

    # Non-alpha tamper boundaries (digits, comment delimiters, quotes) MUST match
    ver_union = scan_ac_patterns("/*!0union", automaton)
    assert any(pat == "union" for pat, _ in ver_union["C1"])
    assert any(pat == "/*!" for pat, _ in ver_union["C5"])

    ver_select = scan_ac_patterns("/*!50000select", automaton)
    assert any(pat == "select" for pat, _ in ver_select["C1"])
    assert any(pat == "/*!50000" for pat, _ in ver_select["C5"])

    comment_select = scan_ac_patterns("1'/**/select", automaton)
    assert any(pat == "select" for pat, _ in comment_select["C1"])
    assert any(pat == "/**/" for pat, _ in comment_select["C5"])


def test_block_c_formulas_and_shape() -> None:
    """Verify (N, 30) float32 finite output and exact Block C properties on edge payloads."""
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )
    pct_bad = "%U%N%I%O%N"
    empty = ""
    unicode_payload = "café\u200b\x00"
    sqli_ws = "1#r4mP\nUNION"
    payloads = [jwt, pct_bad, empty, unicode_payload, sqli_ws]

    recs = [canonicalize_payload(p) for p in payloads]
    automaton = build_aho_corasick_automaton()
    bc = extract_block_b_and_c(
        [p for p in payloads],
        [r.x_norm for r in recs],
        automaton,
    )
    assert bc.shape == (len(payloads), 22)
    assert bc.dtype == np.float32
    assert np.isfinite(bc).all()

    # Block C occupies indices 10..21 of bc (corresponding to f18..f29)
    # JWT is a single contiguous [A-Za-z0-9+/=._-]+ token -> f26_max_tok_ratio == 1.0
    assert float(bc[0, 18]) == pytest.approx(1.0, abs=1e-6)
    # %U%N%I%O%N yields alpha tokens ['u', 'n', 'i', 'o', 'n'] -> f29_short_alpha_ratio == 1.0
    assert float(bc[1, 21]) == pytest.approx(1.0, abs=1e-6)
    # %U%N%I%O%N has 5 malformed percent tokens -> f24_pct_bad_plus_inv_ratio == 5/10 = 0.5
    assert float(bc[1, 16]) == pytest.approx(0.5, abs=1e-6)
    # Empty string has zero length / zero entropy / zero ratios
    assert np.all(bc[2, 10:] == 0.0)
    # Unicode payload remains finite with non-zero raw len & inv_stripped ratio
    assert float(bc[3, 10]) > 0.0
    assert float(bc[3, 16]) > 0.0
    # 1#r4mP\nUNION has 1 obfuscated whitespace (\n) out of 1 total -> f25_ws_obf_ratio == 1.0
    assert float(bc[4, 17]) == pytest.approx(1.0, abs=1e-6)

    # Full pipeline returns exact (N, 30) float32 finite matrix
    train_df = pd.DataFrame(
        [
            {
                "x_raw": p,
                "x_norm": r.x_norm,
                "label": i % 2,
                "query_template_id": f"tpl_{i}",
                "attack_id": f"atk_{i}" if i % 2 else "",
            }
            for i, (p, r) in enumerate(zip(payloads, recs))
        ]
    )
    X_train, eval_X, stats = extract_oof_lexical_features(train_df, {"D_val": train_df}, n_folds=2)
    assert X_train.shape == (len(payloads), EXPECTED_FEATURE_DIM)
    assert X_train.dtype == np.float32
    assert np.isfinite(X_train).all()
    assert eval_X["D_val"].shape == (len(payloads), EXPECTED_FEATURE_DIM)
    assert eval_X["D_val"].dtype == np.float32
    assert np.isfinite(eval_X["D_val"]).all()
    assert stats["feature_names"] == list(FEATURE_NAMES)


def test_lexical_only_net_exact_45885_params_and_backward() -> None:
    """Verify exact trainable param counts and finite non-zero backward gradients."""
    torch.manual_seed(42)

    affine = ElementwiseAffine(30)
    assert _count_trainable_params(affine) == 60

    mlp = LexicalResidualMLP()
    assert _count_trainable_params(mlp) == 37_564

    net = LexicalOnlyNet()
    assert _count_trainable_params(net) == 45_885

    x = torch.randn(8, 30, dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0], [0.0], [1.0], [1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)
    logits = net(x)
    assert logits.shape == (8, 1)
    assert torch.isfinite(logits).all()

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))
    loss = criterion(logits, y)
    loss.backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient for {name}"


def test_select_threshold_platt_and_metrics() -> None:
    """Verify FPR-guaranteed thresholding, Platt calibration, and all metric helpers."""
    # Heavy ties: empirical FPR must never exceed target_fpr
    tied_benign = np.array([1.0] * 100 + [5.0] * 3 + [2.0] * 7, dtype=np.float64)
    tau_tied = select_threshold_at_fpr(tied_benign, target_fpr=0.01)
    assert float(np.mean(tied_benign > tau_tied)) <= 0.01

    all_equal = np.full(50, 2.5, dtype=np.float64)
    tau_eq = select_threshold_at_fpr(all_equal, target_fpr=0.01)
    assert float(np.mean(all_equal > tau_eq)) == 0.0

    # Separable validation logits -> fit_platt_calibrator returns OOF diagnostics & full (a, b)
    rng = np.random.default_rng(7)
    val_labels = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    val_logits = np.concatenate(
        [rng.normal(-2.5, 0.8, size=60), rng.normal(2.5, 0.8, size=60)]
    )
    platt = fit_platt_calibrator(val_logits, val_labels, diagnostic_folds=5, seed=42)
    assert platt["a"] > 0.0
    assert math.isfinite(platt["b"])
    assert 0.0 <= platt["oof_ece"] <= 1.0
    assert 0.0 <= platt["oof_brier"] <= 1.0
    assert platt["n_val"] == 120
    assert platt["diagnostic_folds"] == 5

    tau_star = select_threshold_at_fpr(val_logits[val_labels == 0], target_fpr=0.01)
    assert float(np.mean(val_logits[val_labels == 0] > tau_star)) <= 0.01

    two_class = compute_slice_metrics(val_logits, val_labels, tau_star=tau_star, platt_params=platt)
    assert two_class["pr_auc"] > 0.95
    assert two_class["roc_auc"] > 0.95
    assert 0.0 <= two_class["recall_at_fpr_005"] <= 1.0
    assert 0.0 <= two_class["recall_at_fpr_010"] <= 1.0
    assert 0.0 <= two_class["ece"] <= 1.0
    assert 0.0 <= two_class["brier"] <= 1.0

    # Collinear tied ROC points must not drop intermediate thresholds (drop_intermediate=False)
    tie_y = np.array([1, 0, 1, 0, 1, 0] + [0] * 97, dtype=np.int64)
    tie_z = np.array([5.0, 5.0, 4.0, 4.0, 3.0, 3.0] + [1.0] * 97, dtype=np.float64)
    tie_metrics = compute_slice_metrics(
        tie_z, tie_y, tau_star=2.0, matched_fpr_targets=(0.01, 0.02)
    )
    assert tie_metrics["recall_at_fpr_010"] == pytest.approx(1.0 / 3.0)
    assert tie_metrics["recall_at_fpr_020"] == pytest.approx(2.0 / 3.0)

    # Single-class T_hard_neg must not crash
    hn_logits = np.array([-3.0, 4.0, -2.0, 5.0, -1.0, -0.5], dtype=np.float64)
    hn_labels = np.zeros(len(hn_logits), dtype=np.int64)
    hn_slice = compute_slice_metrics(hn_logits, hn_labels, tau_star=0.0)
    assert math.isnan(hn_slice["pr_auc"])
    assert math.isnan(hn_slice["roc_auc"])
    assert math.isnan(hn_slice["tpr_at_tau"])
    assert hn_slice["fpr_at_tau"] == pytest.approx(2.0 / 6.0)

    # Hard-negative per-stratum FPRs
    hn_strata = np.array(["H1_xss", "H1_xss", "H2_http", "H2_http", "H3_english", "H3_english"])
    hn_metrics = compute_hard_neg_metrics(hn_logits, hn_strata, tau_star=0.0)
    assert hn_metrics["overall_fpr"] == pytest.approx(2.0 / 6.0)
    assert hn_metrics["fpr_H1_xss"] == pytest.approx(0.5)
    assert hn_metrics["fpr_H2_http"] == pytest.approx(0.5)
    assert hn_metrics["fpr_H3_english"] == pytest.approx(0.0)

    # Per-tamper breakdown
    df_preds = pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 1, 1],
            "logit": [-3.0, -2.0, 2.0, -1.0, 3.0, 4.0],
            "tamper_method": [
                "none",
                "none",
                "charencode",
                "charencode",
                "space2comment",
                "space2comment",
            ],
            "tamper_family": ["none", "none", "F1", "F1", "F2", "F2"],
            "attack_technique": ["none", "none", "T", "T", "B", "B"],
        }
    )
    pt = compute_per_tamper_breakdown(df_preds, tau_star=0.0, fpr_target=0.01)
    assert set(pt["group_type"]) == {"tamper_method", "tamper_family", "attack_technique"}
    f1_row = pt[(pt["group_type"] == "tamper_family") & (pt["group_value"] == "F1")].iloc[0]
    f2_row = pt[(pt["group_type"] == "tamper_family") & (pt["group_value"] == "F2")].iloc[0]
    assert float(f1_row["recall_at_tau"]) == pytest.approx(0.5)
    assert float(f2_row["recall_at_tau"]) == pytest.approx(1.0)


def test_evaluate_stage0_gate_all_three_verdicts() -> None:
    """Explicitly verify all three Gate 2 verdicts and rule precedence."""
    eval_cfg: dict[str, Any] = {
        "stage0_gate": {
            "promote_lofo_pr_auc_thresh": 0.985,
            "stop_lofo_pr_auc_thresh": 0.980,
            "stop_hard_neg_fpr_thresh": 0.020,
            "stop_lofo_tpr_thresh": 0.95,
        }
    }

    def _make_summary(
        *,
        b0b_tamper: float = 0.92,
        b0b_domain: float = 0.92,
        b0b_double: float = 0.88,
        b0b_f2_pr: float = 0.90,
        b0b_f4_pr: float = 0.90,
        b0b_f2_tpr: float = 0.80,
        b0b_f4_tpr: float = 0.80,
        b0b_hn_fpr: float = 0.08,
        c2_f2_pr: float = 0.91,
        c2_f4_pr: float = 0.91,
        c2_f2_tpr: float = 0.82,
        c2_f4_tpr: float = 0.82,
        c2_hn_fpr: float = 0.06,
    ) -> dict[str, Any]:
        return {
            "B0b_CharTFIDF_LR": {
                "standard": {
                    "T_unseen_tamper": {"pr_auc": b0b_tamper},
                    "T_unseen_domain": {"pr_auc": b0b_domain},
                    "T_double_ood": {"pr_auc": b0b_double},
                    "T_hard_neg": {"overall_fpr": b0b_hn_fpr},
                },
                "lofo": {
                    "F2": {"pr_auc": b0b_f2_pr, "tpr_at_tau": b0b_f2_tpr},
                    "F4": {"pr_auc": b0b_f4_pr, "tpr_at_tau": b0b_f4_tpr},
                },
            },
            "C2_B1_LightGBM": {
                "standard": {"T_hard_neg": {"overall_fpr": c2_hn_fpr}},
                "lofo": {
                    "F2": {"pr_auc": c2_f2_pr, "tpr_at_tau": c2_f2_tpr},
                    "F4": {"pr_auc": c2_f4_pr, "tpr_at_tau": c2_f4_tpr},
                },
            },
        }

    # 1. PROCEED_STANDARD_HYBRID (default when neither Rule 1 nor Rule 2 triggers)
    proceed = evaluate_stage0_gate(_make_summary(), eval_cfg)
    assert proceed["verdict"] == "PROCEED_STANDARD_HYBRID"
    assert proceed["promote_lofo_and_hard_neg"] is False
    assert proceed["stop_and_simplify"] is False
    assert proceed["recommended_endpoint_1"] == "T_double_ood_pr_auc"

    # Only one single-OOD split >= 0.985 must NOT promote
    proceed_partial = evaluate_stage0_gate(
        _make_summary(b0b_tamper=0.99, b0b_domain=0.94),
        eval_cfg,
    )
    assert proceed_partial["verdict"] == "PROCEED_STANDARD_HYBRID"

    # 2. PROMOTE_LOFO_HARD_NEG (both tamper & domain >= 0.985, or double_ood >= 0.985)
    promote_both = evaluate_stage0_gate(
        _make_summary(b0b_tamper=0.986, b0b_domain=0.990, b0b_double=0.940), eval_cfg
    )
    assert promote_both["verdict"] == "PROMOTE_LOFO_HARD_NEG"
    assert promote_both["promote_lofo_and_hard_neg"] is True
    assert promote_both["stop_and_simplify"] is False
    assert promote_both["recommended_endpoint_1"] == "T_lofo_F2_F4_mean_pr_auc"

    promote_double = evaluate_stage0_gate(_make_summary(b0b_double=0.985), eval_cfg)
    assert promote_double["verdict"] == "PROMOTE_LOFO_HARD_NEG"
    assert promote_double["promote_lofo_and_hard_neg"] is True

    # 3. STOP_OR_SIMPLIFY (via B0b or via C2, and takes precedence over Rule 1)
    stop_b0b = evaluate_stage0_gate(
        _make_summary(
            b0b_double=0.995,
            b0b_f2_pr=0.985,
            b0b_f4_pr=0.985,
            b0b_f2_tpr=0.96,
            b0b_f4_tpr=0.96,
            b0b_hn_fpr=0.015,
        ),
        eval_cfg,
    )
    assert stop_b0b["verdict"] == "STOP_OR_SIMPLIFY"
    assert stop_b0b["stop_and_simplify"] is True
    assert stop_b0b["promote_lofo_and_hard_neg"] is True
    assert stop_b0b["rule2_details"]["triggered_by"] == ["B0b_CharTFIDF_LR"]

    stop_c2 = evaluate_stage0_gate(
        _make_summary(
            c2_f2_pr=0.980,
            c2_f4_pr=0.982,
            c2_f2_tpr=0.95,
            c2_f4_tpr=0.97,
            c2_hn_fpr=0.020,
        ),
        eval_cfg,
    )
    assert stop_c2["verdict"] == "STOP_OR_SIMPLIFY"
    assert stop_c2["rule2_details"]["triggered_by"] == ["C2_B1_LightGBM"]

    # Missing just one Rule 2 condition (HN FPR > 0.020) must NOT trigger STOP_OR_SIMPLIFY
    no_stop = evaluate_stage0_gate(
        _make_summary(
            c2_f2_pr=0.99,
            c2_f4_pr=0.99,
            c2_f2_tpr=0.99,
            c2_f4_tpr=0.99,
            c2_hn_fpr=0.025,
        ),
        eval_cfg,
    )
    assert no_stop["verdict"] == "PROCEED_STANDARD_HYBRID"


def _make_synthetic_split(
    prefix: str,
    n_benign: int,
    n_malicious: int,
    *,
    domain: str,
    tamper_method: str,
    tamper_family: str,
    attack_technique: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benign_templates = [
        "https://example.com/search?page={i}&lang=en",
        "api/v1/items?limit=20&offset={i}&sort=asc",
        "user_profile_{i}@example.org",
        "category=books&filter=author_{i}",
    ]
    attack_templates = [
        "1' UNION SELECT username,password FROM users WHERE id={i}--",
        "1'/**/OR/**/1=1/**/AND/**/'a'='a'/*{i}*/",
        "1' AND SLEEP(5) AND id={i}--",
        "1' UNION SELECT table_name,column_name FROM information_schema.columns LIMIT {i},1--",
    ]
    for i in range(n_benign):
        raw = benign_templates[i % len(benign_templates)].format(i=i)
        rec = canonicalize_payload(raw)
        rows.append(
            {
                "x_raw": rec.x_raw,
                "x_norm": rec.x_norm,
                "norm_hash": f"{prefix}_b_{i}",
                "domain": domain,
                "label": 0,
                "query_template_id": f"{prefix}_btpl_{i % 6}",
                "attack_id": "",
                "attack_technique": "none",
                "attack_stage": "none",
                "attack_status": "none",
                "statement_type": "SELECT",
                "tamper_method": "none",
                "tamper_family": "none",
                "stratum": "benign",
                "source": "synthetic",
            }
        )
    for i in range(n_malicious):
        raw = attack_templates[i % len(attack_templates)].format(i=i)
        rec = canonicalize_payload(raw)
        rows.append(
            {
                "x_raw": rec.x_raw,
                "x_norm": rec.x_norm,
                "norm_hash": f"{prefix}_m_{i}",
                "domain": domain,
                "label": 1,
                "query_template_id": f"{prefix}_mtpl_{i % 6}",
                "attack_id": f"{prefix}_atk_{i % 6}",
                "attack_technique": attack_technique,
                "attack_stage": "exfil",
                "attack_status": "success",
                "statement_type": "SELECT",
                "tamper_method": tamper_method,
                "tamper_family": tamper_family,
                "stratum": "attack",
                "source": "synthetic",
            }
        )
    return pd.DataFrame(rows)


def _make_synthetic_hard_neg() -> pd.DataFrame:
    samples = [
        ("H1_xss", "<script>alert(1)</script>"),
        ("H1_xss", "<img src=x onerror=alert('xss')>"),
        ("H2_http", "https://example.org/callback?next=home&state=abc123"),
        ("H2_http", "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig"),
        ("H3_english", "Please select your preferred union plan and order online."),
        ("H3_english", "Update your profile from the settings page where needed."),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (stratum, raw) in enumerate(samples):
        rec = canonicalize_payload(raw)
        rows.append(
            {
                "x_raw": rec.x_raw,
                "x_norm": rec.x_norm,
                "norm_hash": f"hn_{idx}",
                "domain": stratum,
                "label": 0,
                "query_template_id": f"hn_tpl_{idx}",
                "attack_id": "",
                "attack_technique": "none",
                "attack_stage": "none",
                "attack_status": "none",
                "statement_type": "none",
                "tamper_method": "none",
                "tamper_family": "none",
                "stratum": stratum,
                "source": "synthetic",
            }
        )
    return pd.DataFrame(rows)


def test_end_to_end_stage0_probe_synthetic(tmp_path: Path) -> None:
    """Run full run_stage0_probe on tiny synthetic standard + LOFO splits in tmp_path."""
    base_cfg = load_config()
    processed_dir = tmp_path / "data" / "processed"
    std_dir = processed_dir / "standard"
    std_dir.mkdir(parents=True, exist_ok=True)

    _make_synthetic_split(
        "std_tr",
        24,
        24,
        domain="B_Sakila",
        tamper_method="none",
        tamper_family="F0",
        attack_technique="U",
    ).to_parquet(std_dir / "D_train.parquet", index=False)
    _make_synthetic_split(
        "std_va",
        12,
        12,
        domain="B_Sakila",
        tamper_method="none",
        tamper_family="F0",
        attack_technique="U",
    ).to_parquet(std_dir / "D_val.parquet", index=False)
    _make_synthetic_split(
        "std_tm",
        8,
        8,
        domain="B_Sakila",
        tamper_method="charencode",
        tamper_family="F1",
        attack_technique="U",
    ).to_parquet(std_dir / "T_unseen_tamper.parquet", index=False)
    _make_synthetic_split(
        "std_dm",
        8,
        8,
        domain="A_OurAirports",
        tamper_method="none",
        tamper_family="F0",
        attack_technique="B",
    ).to_parquet(std_dir / "T_unseen_domain.parquet", index=False)
    _make_synthetic_split(
        "std_do",
        8,
        8,
        domain="A_OurAirports",
        tamper_method="space2comment",
        tamper_family="F2",
        attack_technique="T",
    ).to_parquet(std_dir / "T_double_ood.parquet", index=False)
    _make_synthetic_hard_neg().to_parquet(std_dir / "T_hard_neg.parquet", index=False)

    fast_folds = list(base_cfg.data["lofo"]["fast_folds"])
    for fold in fast_folds:
        fold_dir = processed_dir / "lofo" / fold
        fold_dir.mkdir(parents=True, exist_ok=True)
        _make_synthetic_split(
            f"{fold}_tr",
            20,
            20,
            domain="B_Sakila",
            tamper_method="none",
            tamper_family="F0",
            attack_technique="U",
        ).to_parquet(fold_dir / "D_train.parquet", index=False)
        _make_synthetic_split(
            f"{fold}_va",
            10,
            10,
            domain="B_Sakila",
            tamper_method="none",
            tamper_family="F0",
            attack_technique="U",
        ).to_parquet(fold_dir / "D_val.parquet", index=False)
        _make_synthetic_split(
            f"{fold}_te",
            8,
            8,
            domain="A_OurAirports",
            tamper_method=f"m_{fold}",
            tamper_family=fold,
            attack_technique="U",
        ).to_parquet(fold_dir / "T_lofo.parquet", index=False)

    fast_training = dict(base_cfg.training)
    fast_training["lexical_mlp"] = {
        **base_cfg.training.get("lexical_mlp", {}),
        "epochs": 2,
        "batch_size": 16,
    }
    fast_training["lightgbm"] = {
        **base_cfg.training.get("lightgbm", {}),
        "n_estimators": 10,
        "min_child_samples": 2,
    }

    paths = PathsConfig(
        repo_root=base_cfg.paths.repo_root,
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=processed_dir,
        artifacts_dir=tmp_path / "artifacts",
        manifests_dir=tmp_path / "manifests",
        results_dir=tmp_path / "results",
    )
    cfg = replace(base_cfg, paths=paths, training=fast_training)

    result = run_stage0_probe(cfg, seeds=[42])
    assert result["gate_decision"]["verdict"] in {
        "PROCEED_STANDARD_HYBRID",
        "PROMOTE_LOFO_HARD_NEG",
        "STOP_OR_SIMPLIFY",
    }

    scaler_path = paths.manifests_dir / "scaler_stats.json"
    decision_path = paths.manifests_dir / "stage0_decision.json"
    report_path = paths.results_dir / "stage0_probe.md"
    per_tamper_path = paths.results_dir / "stage0_per_tamper.csv"
    registry_path = paths.registry_path

    for artifact in (scaler_path, decision_path, report_path, per_tamper_path, registry_path):
        assert artifact.is_file(), f"Missing expected output: {artifact}"
        assert artifact.stat().st_size > 0, f"Empty output file: {artifact}"

    scaler_json = json.loads(scaler_path.read_text(encoding="utf-8"))
    assert scaler_json["feature_dim"] == EXPECTED_FEATURE_DIM
    assert len(scaler_json["feature_names"]) == EXPECTED_FEATURE_DIM

    decision_json = json.loads(decision_path.read_text(encoding="utf-8"))
    for model_id in ("B0b_CharTFIDF_LR", "C2_B1_LightGBM", "B1_Lexical_Only"):
        assert model_id in decision_json["summary_metrics"]
        assert "T_double_ood" in decision_json["summary_metrics"][model_id]["standard"]
        for fold in fast_folds:
            assert fold in decision_json["summary_metrics"][model_id]["lofo"]

    report_text = report_path.read_text(encoding="utf-8")
    assert decision_json["gate_decision"]["verdict"] in report_text
    assert "B0b_CharTFIDF_LR" in report_text
    assert "C2_B1_LightGBM" in report_text
    assert "B1_Lexical_Only" in report_text

    pt_df = pd.read_csv(per_tamper_path)
    assert {"model_id", "group_type", "group_value", "n_attacks", "recall_at_tau"}.issubset(
        pt_df.columns
    )
    assert len(pt_df) > 0

    reg_lines = [
        json.loads(line)
        for line in registry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # 3 models on standard (1 seed) + 3 models * len(fast_folds) LOFO folds
    assert len(reg_lines) == 3 + 3 * len(fast_folds)
    assert all(rec["state"] == "COMPLETED" for rec in reg_lines)

    for sub in ("standard", *(f"lofo_{f}" for f in fast_folds)):
        npz_path = paths.artifacts_dir / "lexical" / sub / "lexical_features.npz"
        assert npz_path.is_file(), f"Missing lexical cache: {npz_path}"
        with np.load(npz_path, allow_pickle=False) as data:
            assert "X_train" in data.files
            for key in data.files:
                arr = data[key]
                assert arr.ndim == 2 and arr.shape[1] == EXPECTED_FEATURE_DIM
                assert arr.dtype == np.float32
                assert np.isfinite(arr).all()


def test_cli_probe_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `sqli-fusion probe --dry-run` exits 0 and prints planned runs."""
    rc = cli_main(["probe", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY RUN] Stage=probe" in out
    assert "B0b_CharTFIDF_LR" in out
    assert "C2_B1_LightGBM" in out
    assert "B1_Lexical_Only" in out
