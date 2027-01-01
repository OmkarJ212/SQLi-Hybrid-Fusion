"""Fast CPU end-to-end test for train/pause/resume/eval/figures pipeline."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import BertConfig, BertModel

from sqli_fusion.config import PathsConfig, ProjectConfig
from sqli_fusion.evaluation.eval_runner import run_full_evaluation
from sqli_fusion.evaluation.figures import generate_all_figures
from sqli_fusion.features.lexical import save_lexical_cache
from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM
from sqli_fusion.provenance import read_json
from sqli_fusion.training.trainer import train_single_run


def _make_tiny_bert() -> BertModel:
    cfg = BertConfig(
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        vocab_size=512,
    )
    return BertModel(cfg)


class _WhitespaceMockTokenizer:
    """Deterministic offline tokenizer requiring zero network access."""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    unk_token_id = 3

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_attention_mask: bool = True,
        **kwargs: Any,
    ) -> dict[str, list[int]]:
        del kwargs
        ids = [(sum(tok.encode("utf-8")) % 490) + 10 for tok in str(text).split()]
        if add_special_tokens:
            ids = [self.cls_token_id, *ids, self.sep_token_id]
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        out: dict[str, list[int]] = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        return out

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> list[int]:
        return self(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
            **kwargs,
        )["input_ids"]


def _make_split_df(
    prefix: str,
    n_rows: int,
    *,
    hard_neg: bool = False,
    tamper_family: str = "F2",
    tamper_method: str = "comment_inject",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strata_cycle = ["H1_xss", "H2_http", "H3_english"]
    for i in range(n_rows):
        if hard_neg:
            label = 0
            stratum = strata_cycle[i % len(strata_cycle)]
            text = f"benign {stratum} sample {prefix} token{i}"
            t_method = "none"
            t_family = "none"
            domain = "HardNeg"
            atk_id = ""
            q_id = f"{prefix}_hn_{i}"
        else:
            label = 1 if (i % 2 == 0) else 0
            stratum = "malicious" if label == 1 else "benign"
            text = (
                f"union select pass from users where id={i}"
                if label == 1
                else f"search catalog item {prefix} page {i}"
            )
            t_method = tamper_method if label == 1 else "none"
            t_family = tamper_family if label == 1 else "none"
            domain = "D_OracleHR" if "ood" in prefix or "domain" in prefix else "A_OurAirports"
            atk_id = f"{prefix}_atk_{i // 2}" if label == 1 else ""
            q_id = f"{prefix}_tpl_{i // 2}"
        rows.append(
            {
                "x_raw": text,
                "x_norm": text,
                "label": label,
                "domain": domain,
                "stratum": stratum,
                "tamper_method": t_method,
                "tamper_family": t_family,
                "attack_technique": "tautology" if label == 1 else "none",
                "attack_id": atk_id,
                "query_template_id": q_id,
                "norm_hash": f"hash_{prefix}_{i}",
            }
        )
    return pd.DataFrame(rows)


def _build_temp_cfg(project_config: ProjectConfig, tmp_path: Path) -> ProjectConfig:
    data_dir = tmp_path / "data"
    paths = PathsConfig(
        repo_root=project_config.paths.repo_root,
        data_dir=data_dir,
        raw_data_dir=data_dir / "raw",
        processed_data_dir=data_dir / "processed",
        artifacts_dir=tmp_path / "artifacts",
        manifests_dir=tmp_path / "manifests",
        results_dir=tmp_path / "results",
    )
    training = copy.deepcopy(project_config.training)
    training["transformer"]["epochs"] = 2
    training["transformer"]["batch_size_phys"] = 8
    training["transformer"]["grad_accum_steps"] = 1
    training["transformer"]["val_interval_epochs"] = 0.5
    training["transformer"]["early_stop_patience"] = 4
    training["lexical_mlp"]["epochs"] = 2
    training["lexical_mlp"]["batch_size"] = 8

    evaluation = copy.deepcopy(project_config.evaluation)
    evaluation["confirmatory"]["bootstrap_resamples"] = 50
    evaluation["platt_oof_diagnostic_folds"] = 2

    features = copy.deepcopy(project_config.features)
    features["l_max_tokens"] = 24

    return replace(
        project_config,
        paths=paths,
        training=training,
        evaluation=evaluation,
        features=features,
    )


def test_train_pause_resume_eval_and_figures_e2e(
    project_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    """Exercise pause/resume/skip, gate_mean logging, full eval outputs, and figures on CPU."""
    cfg = _build_temp_cfg(project_config, tmp_path)
    split_dir = cfg.paths.processed_data_dir / "standard"
    split_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.manifests_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "D_train": _make_split_df("train", 16),
        "D_val": _make_split_df("val", 8),
        "T_unseen_tamper": _make_split_df(
            "tamper", 8, tamper_family="F2", tamper_method="space2comment"
        ),
        "T_unseen_domain": _make_split_df("domain", 8, tamper_family="none", tamper_method="none"),
        "T_double_ood": _make_split_df(
            "double_ood", 8, tamper_family="F4", tamper_method="charencode"
        ),
        "T_hard_neg": _make_split_df("hardneg", 6, hard_neg=True),
    }
    for name, df in splits.items():
        df.to_parquet(split_dir / f"{name}.parquet", index=False)

    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(16, EXPECTED_FEATURE_DIM)).astype(np.float32)
    X_eval = {
        name: rng.normal(0.0, 1.0, size=(len(df), EXPECTED_FEATURE_DIM)).astype(np.float32)
        for name, df in splits.items()
        if name != "D_train"
    }
    save_lexical_cache(
        cfg.paths.artifacts_dir / "lexical" / "standard",
        X_train,
        X_eval,
        {"mean": [0.0] * EXPECTED_FEATURE_DIM, "std": [1.0] * EXPECTED_FEATURE_DIM},
    )

    tok = _WhitespaceMockTokenizer()

    # 1. B2_BERT_Retrained: pause at max_steps=1 -> RUNNING -> resume -> COMPLETED -> skip
    b2_pause = train_single_run(
        protocol="std",
        model_id="B2_BERT_Retrained",
        seed=42,
        cfg=cfg,
        resume=False,
        device="cpu",
        max_steps=1,
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert b2_pause["state"] == "RUNNING"
    b2_status_path = cfg.paths.runs_dir / "std__B2_BERT_Retrained__seed42" / "status.json"
    assert read_json(b2_status_path)["state"] == "RUNNING"

    b2_done = train_single_run(
        protocol="std",
        model_id="B2_BERT_Retrained",
        seed=42,
        cfg=cfg,
        resume=True,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert b2_done["state"] == "COMPLETED"

    b2_skip = train_single_run(
        protocol="std",
        model_id="B2_BERT_Retrained",
        seed=42,
        cfg=cfg,
        resume=True,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert b2_skip["state"] == "COMPLETED"

    # 2. H2_Gated_Hybrid: pause at max_steps=1 -> RUNNING -> resume -> COMPLETED + gate_mean
    h2_pause = train_single_run(
        protocol="std",
        model_id="H2_Gated_Hybrid",
        seed=42,
        cfg=cfg,
        resume=False,
        device="cpu",
        max_steps=1,
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert h2_pause["state"] == "RUNNING"

    h2_done = train_single_run(
        protocol="std",
        model_id="H2_Gated_Hybrid",
        seed=42,
        cfg=cfg,
        resume=True,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert h2_done["state"] == "COMPLETED"
    h2_preds = pd.read_parquet(
        cfg.paths.runs_dir / "std__H2_Gated_Hybrid__seed42" / "predictions" / "T_double_ood.parquet"
    )
    assert "gate_mean" in h2_preds.columns
    assert np.isfinite(h2_preds["gate_mean"].to_numpy()).all()

    # 3. A3_Gate_ModDrop_Aux: COMPLETED + gate_mean
    a3_done = train_single_run(
        protocol="std",
        model_id="A3_Gate_ModDrop_Aux",
        seed=42,
        cfg=cfg,
        resume=False,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    assert a3_done["state"] == "COMPLETED"
    a3_preds = pd.read_parquet(
        cfg.paths.runs_dir
        / "std__A3_Gate_ModDrop_Aux__seed42"
        / "predictions"
        / "T_double_ood.parquet"
    )
    assert "gate_mean" in a3_preds.columns
    assert np.isfinite(a3_preds["gate_mean"].to_numpy()).all()

    # 4. B1_Lexical_Only: COMPLETED
    b1_done = train_single_run(
        protocol="std",
        model_id="B1_Lexical_Only",
        seed=42,
        cfg=cfg,
        resume=False,
        device="cpu",
    )
    assert b1_done["state"] == "COMPLETED"

    # 5. Full evaluation -> all 7 result artifacts exist and are non-empty
    run_full_evaluation(cfg, protocol="std")
    expected_results = [
        "main_ablation.md",
        "component_ablation.md",
        "lofo_breakdown.md",
        "controls_appendix.md",
        "zero_overlap_audit.md",
        "confirmatory_stats.json",
        "per_tamper_breakdown.csv",
    ]
    for filename in expected_results:
        path = cfg.paths.results_dir / filename
        assert path.is_file(), f"Missing evaluation artifact: {path}"
        assert path.stat().st_size > 0, f"Empty evaluation artifact: {path}"

    conf = read_json(cfg.paths.results_dir / "confirmatory_stats.json")
    assert conf["status"] == "COMPLETED"

    # 6. Figures -> both PNGs exist and are non-empty
    rendered = generate_all_figures(cfg)
    assert "fig1" in rendered and "fig2" in rendered
    for fig_name in (
        "fig1_per_tamper_family_lofo.png",
        "fig2_gate_activations_reg_vs_unreg.png",
    ):
        fig_path = cfg.paths.results_dir / "figures" / fig_name
        assert fig_path.is_file(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 0, f"Empty figure: {fig_path}"
        assert fig_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_adversarial_fp16_lofo_provenance_and_edge_cases(
    project_config: ProjectConfig,
    tmp_path: Path,
) -> None:
    """Verify fp16 loss safety, single-class triplet mining, collate picklability, & LOFO hashes."""
    import functools
    import pickle

    import torch

    from sqli_fusion.data.dataset import dynamic_collate_fn
    from sqli_fusion.models.external import _mine_batch_triplets
    from sqli_fusion.provenance import atomic_write_json
    from sqli_fusion.training.losses import compute_hybrid_loss

    # 1. functools.partial(dynamic_collate_fn, ...) must be picklable for num_workers > 0
    collate = functools.partial(dynamic_collate_fn, pad_token_id=0, max_tokens=192)
    restored = pickle.loads(pickle.dumps(collate))
    assert restored.keywords["pad_token_id"] == 0
    assert restored.keywords["max_tokens"] == 192

    # 2. compute_hybrid_loss handles fp16 tensors + pos_weight=2.0 cleanly in float32
    logits = torch.tensor([[2.0], [-1.5], [0.5], [-0.2]], dtype=torch.float16, requires_grad=True)
    z_bert = torch.tensor([[1.0], [-1.0], [0.2], [-0.3]], dtype=torch.float16, requires_grad=True)
    z_lex = torch.tensor([[0.8], [-0.7], [0.1], [-0.4]], dtype=torch.float16, requires_grad=True)
    g_raw = torch.full((4, 128), 0.6, dtype=torch.float16, requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    out = compute_hybrid_loss(
        {
            "logits": logits,
            "z_bert": z_bert,
            "z_lex": z_lex,
            "g_raw": g_raw,
            "active_mask": torch.tensor([True, True, False, True]),
        },
        labels,
        pos_weight=2.0,
        lambda_bert=0.20,
        lambda_lex=0.30,
        lambda_gate=0.05,
    )
    assert out["loss"].dtype == torch.float32
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for t in (logits, z_bert, z_lex, g_raw):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # 3. Single-class mini-batch triplet mining must return None without crashing
    emb = torch.randn(6, 16, dtype=torch.float32)
    same_labels = torch.ones(6, dtype=torch.int64)
    assert _mine_batch_triplets(emb, same_labels) is None

    # 4. Cross-protocol std + lofo_F2 runs share consistent provenance hashes under eval_runner
    cfg = _build_temp_cfg(project_config, tmp_path)
    cfg.paths.manifests_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cfg.paths.manifests_dir / "split_manifest.json", {"version": 1})
    atomic_write_json(cfg.paths.manifests_dir / "lofo_manifest.json", {"version": 2})
    atomic_write_json(cfg.paths.manifests_dir / "scaler_stats.json", {"dim": 30})

    std_dir = cfg.paths.processed_data_dir / "standard"
    lofo_dir = cfg.paths.processed_data_dir / "lofo" / "F2"
    std_dir.mkdir(parents=True, exist_ok=True)
    lofo_dir.mkdir(parents=True, exist_ok=True)

    for name, df in {
        "D_train": _make_split_df("train", 16),
        "D_val": _make_split_df("val", 8),
        "T_unseen_tamper": _make_split_df("tamper", 8, tamper_family="F2"),
        "T_unseen_domain": _make_split_df("domain", 8),
        "T_double_ood": _make_split_df("double_ood", 8, tamper_family="F4"),
    }.items():
        df.to_parquet(std_dir / f"{name}.parquet", index=False)

    for name, df in {
        "D_train": _make_split_df("lofo_tr", 16),
        "D_val": _make_split_df("lofo_val", 8),
        "T_lofo": _make_split_df("lofo_te", 8, tamper_family="F2"),
    }.items():
        df.to_parquet(lofo_dir / f"{name}.parquet", index=False)

    tok = _WhitespaceMockTokenizer()
    train_single_run(
        protocol="std",
        model_id="B2_BERT_Retrained",
        seed=42,
        cfg=cfg,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )
    train_single_run(
        protocol="lofo_F2",
        model_id="B2_BERT_Retrained",
        seed=42,
        cfg=cfg,
        device="cpu",
        bert_model=_make_tiny_bert(),
        tokenizer=tok,
    )

    summary = run_full_evaluation(cfg, protocol="std", allow_mixed_hashes=False)
    assert summary["provenance"]["consistent"] is True
    assert summary["runs_evaluated"] == 2
