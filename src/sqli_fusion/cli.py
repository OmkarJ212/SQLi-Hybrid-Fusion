"""Unified command-line interface for SQLi Hybrid Fusion."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from sqli_fusion import SPEC_VERSION, __version__
from sqli_fusion.config import compute_config_hash, load_config, validate_config
from sqli_fusion.data.splits import build_standard_and_lofo_splits
from sqli_fusion.models.registry import load_model_specs
from sqli_fusion.provenance import make_run_id, read_json

SUITE_TRAINING_MODELS: dict[str, list[str]] = {
    "primary": ["B2_BERT_Retrained", "H1_Symmetric_Concat", "H2_Gated_Hybrid"],
    "descriptive": ["A1_GateOnly", "A2_Gate_ModDrop", "A3_Gate_ModDrop_Aux", "C4_BERT_Raw"],
    "stage0": ["B0_Nitvob_OffShelf", "B0b_CharTFIDF_LR", "B1_Lexical_Only", "C2_B1_LightGBM"],
    "control": ["C1_B0_on_x_norm", "C2_B1_LightGBM", "C3_LateFusion_Stack", "C4_BERT_Raw"],
}


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    summaries = validate_config(cfg)
    cfg_hash = compute_config_hash(cfg)
    specs = load_model_specs(cfg)

    print(f"SQLi Hybrid Fusion v{__version__} | Spec v{SPEC_VERSION}")
    print(f"config_hash: {cfg_hash}")
    print(f"data_dir:      {cfg.paths.data_dir}")
    print(f"artifacts_dir: {cfg.paths.artifacts_dir}")
    print(f"manifests_dir: {cfg.paths.manifests_dir}")
    print(f"results_dir:   {cfg.paths.results_dir}")
    print("Template feasibility (cap=400):")
    for line in summaries:
        print(f"  - {line}")
    print(f"Registered models ({len(specs)}): {', '.join(specs.keys())}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    manifests = (
        sorted(
            p
            for p in cfg.paths.manifests_dir.iterdir()
            if p.is_file() and p.suffix in {".json", ".csv"}
        )
        if cfg.paths.manifests_dir.is_dir()
        else []
    )
    print(f"Manifests ({len(manifests)}) in {cfg.paths.manifests_dir}:")
    for manifest in manifests:
        print(f"  - {manifest.name}")

    runs_dir = cfg.paths.runs_dir
    status_files = sorted(runs_dir.glob("*/status.json")) if runs_dir.is_dir() else []
    print(f"Tracked runs ({len(status_files)}) in {runs_dir}:")
    if not status_files:
        print("  (none yet)")
        return 0
    for status_file in status_files:
        record = read_json(status_file)
        print(
            f"  - {record.get('run_id', status_file.parent.name)} "
            f"[{record.get('state', 'UNKNOWN')}] updated={record.get('updated_at', 'n/a')}"
        )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    validate_config(cfg)

    if args.dry_run:
        fast_folds = cfg.data["lofo"]["fast_folds"]
        print(
            f"[DRY RUN] Stage=audit seed={args.seed} download={args.download} "
            f"skip_hard_negatives={args.skip_hard_negatives}"
        )
        print(f"[DRY RUN] raw_data_dir={cfg.paths.raw_data_dir}")
        print(f"[DRY RUN] processed_data_dir={cfg.paths.processed_data_dir}")
        print(f"[DRY RUN] manifests_dir={cfg.paths.manifests_dir}")
        print("[DRY RUN] Planned actions:")
        if args.download:
            print("  - Download Superviz26-SQL from Zenodo into raw_data_dir")
        print("  - Pin external baseline/dataset versions -> versions.json")
        print(
            "  - Audit insider rows, purge cross-label norm_hash conflicts, "
            "exclude admin templates"
        )
        print("  - Export suspicious_attack_audit.csv and empirical tamper_audit.json")
        print(
            "  - Freeze standard splits "
            "(D_train, D_val, T_unseen_tamper, T_unseen_domain, T_double_ood)"
        )
        if not args.skip_hard_negatives:
            print("  - Ingest and deduplicate T_hard_neg (H1/H2/H3)")
        print(f"  - Freeze LOFO folds ({', '.join(fast_folds)}) -> lofo_manifest.json")
        print("  - Run Gate 1 zero-leakage verification assertions")
        return 0

    result = build_standard_and_lofo_splits(
        cfg,
        seed=args.seed,
        download=args.download,
        skip_hard_negatives=args.skip_hard_negatives,
    )

    audit = result["data_audit"]
    conflict = audit["cross_label_conflict_purge"]
    admin = audit["admin_template_exclusion"]
    susp = audit["suspicious_attack_audit"]
    t_audit = result["tamper_audit"]
    split_m = result["split_manifest"]
    lofo_m = result["lofo_manifest"]
    gate1 = result["gate1_verification"]

    gate1_label = "PASSED" if gate1["passed"] else "FAILED"
    print(f"Step 1 Audit & Split Freeze Complete | seed={result['seed']} | Gate 1: {gate1_label}")
    print(f"Manifests: {result['manifests_dir']}")
    print(f"Parquets:  {result['processed_data_dir']}")
    print(
        f"Hygiene:   insider_excluded={audit['ingestion']['insider_rows_excluded']} | "
        f"conflict_hashes={conflict['conflicting_norm_hashes']} "
        f"(rows={conflict['purged_rows_total']}) | "
        f"admin_templates_removed={admin['removed_template_count']} | "
        f"suspicious_attacks={susp['total_suspicious_rows']}/{susp['total_attacks']} "
        f"({susp['suspicious_rate']:.2%}) | "
        f"trivial_tampers={len(t_audit['trivial_tampers'])}/{t_audit['tamper_count']}"
    )
    print("\nStandard Splits:")
    print(
        f"  {'Split':<18} {'Total':>8} {'Benign':>8} {'Attack':>8} "
        f"{'Templates':>10} {'AttackIDs':>10} {'Downscaled':>11}"
    )
    for name in ("D_train", "D_val", "T_unseen_tamper", "T_unseen_domain", "T_double_ood"):
        meta = split_m["splits"][name]
        print(
            f"  {name:<18} {meta['realized_total']:>8} {meta['realized_benign']:>8} "
            f"{meta['realized_malicious']:>8} {meta['distinct_query_template_ids']:>10} "
            f"{meta['distinct_attack_ids']:>10} {str(meta['downscaled']):>11}"
        )
    hn_status = split_m["hard_negatives"]
    print(
        f"  {'T_hard_neg':<18} status={hn_status.get('status')} "
        f"rows={hn_status.get('total_rows', 0)}"
    )

    print("\nLOFO Folds:")
    print(f"  {'Fold':<6} {'Held-Out Family':<20} {'D_train':>8} {'D_val':>8} {'T_lofo':>8}")
    for fold in lofo_m["fast_folds"]:
        fmeta = lofo_m["folds"][fold]
        fsp = fmeta["splits"]
        print(
            f"  {fold:<6} {fmeta['held_out_family']:<20} "
            f"{fsp['D_train']['realized_total']:>8} "
            f"{fsp['D_val']['realized_total']:>8} "
            f"{fsp['T_lofo']['realized_total']:>8}"
        )
    return 0


def _fmt_probe_val(metrics: dict | None, key: str, *, as_pct: bool = False) -> str:
    if not isinstance(metrics, dict) or key not in metrics:
        return "n/a"
    val = metrics[key]
    if val is None:
        return "n/a"
    fval = float(val)
    if fval != fval:  # NaN check without extra imports
        return "n/a"
    return f"{fval * 100:.2f}%" if as_pct else f"{fval:.4f}"


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    validate_config(cfg)

    seeds = [int(s) for s in (args.seed if args.seed else cfg.training["seeds"])]
    desc_seed = int(cfg.training.get("descriptive_seed", 42))
    fast_folds = [str(f) for f in cfg.data["lofo"]["fast_folds"]]

    if args.dry_run:
        planned = [
            make_run_id("std", "B0b_CharTFIDF_LR", desc_seed),
            make_run_id("std", "C2_B1_LightGBM", desc_seed),
            *[make_run_id("std", "B1_Lexical_Only", s) for s in seeds],
        ]
        for fold in fast_folds:
            proto = f"lofo_{fold}"
            planned.extend(
                [
                    make_run_id(proto, "B0b_CharTFIDF_LR", desc_seed),
                    make_run_id(proto, "C2_B1_LightGBM", desc_seed),
                    make_run_id(proto, "B1_Lexical_Only", desc_seed),
                ]
            )
        print(
            f"[DRY RUN] Stage=probe seeds={seeds} force_recompute={args.force_recompute} "
            f"lofo_folds={fast_folds}"
        )
        print(f"[DRY RUN] artifacts_dir={cfg.paths.artifacts_dir}")
        print(f"[DRY RUN] manifests_dir={cfg.paths.manifests_dir}")
        print(f"[DRY RUN] results_dir={cfg.paths.results_dir}")
        print(f"[DRY RUN] Planned Stage-0 runs ({len(planned)}):")
        for run_id in planned:
            print(f"  - {run_id}")
        return 0

    # Lazy import keeps `check-config` / `status` free of torch & lightgbm dependencies.
    from sqli_fusion.training.probe_runner import run_stage0_probe

    result = run_stage0_probe(
        cfg,
        seeds=args.seed,
        force_recompute=bool(args.force_recompute),
    )
    summary = result["summary_metrics"]
    gate = result["gate_decision"]
    outputs = result["outputs"]

    print(f"Step 2 Stage-0 Empirical Difficulty Probe Complete | Verdict: {gate['verdict']}")
    print(f"  Decision JSON: {outputs['stage0_decision_json']}")
    print(f"  Probe Report:  {outputs['stage0_probe_md']}")
    print(f"  Per-Tamper:    {outputs['stage0_per_tamper_csv']}")

    print("\nStandard OOD PR-AUC & Hard-Negative FPR (@ frozen D_val tau*):")
    print(
        f"  {'Model':<20} {'D_val':>8} {'Tamper':>8} {'Domain':>8} {'DblOOD':>8} {'HN_FPR':>9}"
    )
    for model_id in ("B0b_CharTFIDF_LR", "C2_B1_LightGBM", "B1_Lexical_Only"):
        std = summary.get(model_id, {}).get("standard", {})
        print(
            f"  {model_id:<20} "
            f"{_fmt_probe_val(std.get('D_val'), 'pr_auc'):>8} "
            f"{_fmt_probe_val(std.get('T_unseen_tamper'), 'pr_auc'):>8} "
            f"{_fmt_probe_val(std.get('T_unseen_domain'), 'pr_auc'):>8} "
            f"{_fmt_probe_val(std.get('T_double_ood'), 'pr_auc'):>8} "
            f"{_fmt_probe_val(std.get('T_hard_neg'), 'overall_fpr', as_pct=True):>9}"
        )

    print("\nLOFO PR-AUC (Seed 42):")
    fold_hdr = " ".join(f"{f:>8}" for f in fast_folds)
    print(f"  {'Model':<20} {fold_hdr}")
    for model_id in ("B0b_CharTFIDF_LR", "C2_B1_LightGBM", "B1_Lexical_Only"):
        lofo = summary.get(model_id, {}).get("lofo", {})
        vals = " ".join(f"{_fmt_probe_val(lofo.get(f), 'pr_auc'):>8}" for f in fast_folds)
        print(f"  {model_id:<20} {vals}")

    print(
        f"\nGate 2 Verdict: {gate['verdict']} "
        f"(promote_lofo_and_hard_neg={gate['promote_lofo_and_hard_neg']}, "
        f"stop_and_simplify={gate['stop_and_simplify']}, "
        f"recommended_endpoint_1={gate['recommended_endpoint_1']})"
    )
    return 0


def _resolve_train_plan(args: argparse.Namespace, seeds_default: list[int]) -> list[str]:
    cfg_models = args.models if args.models else SUITE_TRAINING_MODELS[args.suite]
    seeds = args.seed if args.seed else (
        [seeds_default[0]] if args.suite == "descriptive" else seeds_default
    )
    return [make_run_id(args.protocol, model_id, seed) for model_id in cfg_models for seed in seeds]


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    validate_config(cfg)
    seeds_default = [int(s) for s in cfg.training["seeds"]]
    run_ids = _resolve_train_plan(args, seeds_default)
    if args.dry_run:
        print(
            f"[DRY RUN] Stage=train protocol={args.protocol} resume={args.resume} "
            f"max_steps={args.max_steps}"
        )
        print(f"[DRY RUN] artifacts_dir={cfg.paths.artifacts_dir}")
        print(f"[DRY RUN] Planned runs ({len(run_ids)}):")
        for run_id in run_ids:
            print(f"  - {run_id}")
        return 0

    from sqli_fusion.training.trainer import train_single_run

    cfg_models = args.models if args.models else SUITE_TRAINING_MODELS[args.suite]
    seeds = (
        [int(s) for s in args.seed]
        if args.seed
        else ([seeds_default[0]] if args.suite == "descriptive" else seeds_default)
    )
    for model_id in cfg_models:
        for seed in seeds:
            run_id = make_run_id(args.protocol, model_id, seed)
            print(f"[train] Starting {run_id} (resume={args.resume}, max_steps={args.max_steps})")
            train_single_run(
                protocol=args.protocol,
                model_id=model_id,
                seed=seed,
                cfg=cfg,
                resume=bool(args.resume),
                max_steps=args.max_steps,
            )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    validate_config(cfg)
    if args.dry_run:
        print(
            f"[DRY RUN] Stage=evaluate protocol={args.protocol} "
            f"allow_mixed_hashes={args.allow_mixed_hashes}"
        )
        print(f"[DRY RUN] manifests_dir={cfg.paths.manifests_dir}")
        print(f"[DRY RUN] results_dir={cfg.paths.results_dir}")
        return 0

    from sqli_fusion.evaluation.eval_runner import run_full_evaluation

    summary = run_full_evaluation(
        cfg,
        protocol=args.protocol,
        allow_mixed_hashes=bool(args.allow_mixed_hashes),
    )
    print(
        f"Step 5 Evaluation Complete | protocol={summary['protocol']} | "
        f"runs={summary['runs_evaluated']} | "
        f"confirmatory={summary['confirmatory_status']}"
    )
    for key, path in summary["outputs"].items():
        print(f"  - {key}: {path}")
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config_dir) if args.config_dir else None)
    validate_config(cfg)
    if args.dry_run:
        print(f"[DRY RUN] Stage=figures manifests_dir={cfg.paths.manifests_dir}")
        print(f"[DRY RUN] results_dir={cfg.paths.results_dir}")
        return 0

    from sqli_fusion.evaluation.figures import generate_all_figures

    rendered = generate_all_figures(cfg)
    print(f"Step 6 Figures Complete | rendered={len(rendered)}")
    for key, path in rendered.items():
        print(f"  - {key}: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sqli-fusion",
        description="SQLi Hybrid Fusion pipeline CLI (Spec v3.1).",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Optional override path to configs/ directory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-config", help="Validate all 6 YAML configs and print config_hash.")
    sub.add_parser("status", help="Inspect manifests and tracked run status files.")

    audit_p = sub.add_parser("audit", help="Step 1: Label/template audit and split freeze.")
    audit_p.add_argument("--seed", type=int, default=42)
    audit_p.add_argument(
        "--download",
        action="store_true",
        help="Download Superviz26-SQL from Zenodo into raw_data_dir before auditing.",
    )
    audit_p.add_argument(
        "--skip-hard-negatives",
        action="store_true",
        help="Skip ingesting external T_hard_neg sources (H1/H2/H3).",
    )
    audit_p.add_argument("--dry-run", action="store_true")

    probe_p = sub.add_parser("probe", help="Step 2: OOF lexical features and Stage-0 probe.")
    probe_p.add_argument("--seed", type=int, action="append", default=None)
    probe_p.add_argument(
        "--force-recompute",
        action="store_true",
        help="Re-extract OOF lexical features even if cached arrays exist.",
    )
    probe_p.add_argument("--dry-run", action="store_true")

    train_p = sub.add_parser("train", help="Step 3–4: Train neural/hybrid model suites.")
    train_p.add_argument(
        "--suite",
        choices=sorted(SUITE_TRAINING_MODELS.keys()),
        default="primary",
    )
    train_p.add_argument("--models", nargs="+", default=None)
    train_p.add_argument("--protocol", default="std")
    train_p.add_argument("--seed", type=int, action="append", default=None)
    train_p.add_argument("--max-steps", type=int, default=None)
    train_p.add_argument("--resume", action="store_true")
    train_p.add_argument("--dry-run", action="store_true")

    eval_p = sub.add_parser("evaluate", help="Step 5: Calibration, bootstrapping, and tables.")
    eval_p.add_argument("--protocol", default="std")
    eval_p.add_argument("--allow-mixed-hashes", action="store_true")
    eval_p.add_argument("--dry-run", action="store_true")

    fig_p = sub.add_parser("figures", help="Step 6: Render Fig. 1 and Fig. 2.")
    fig_p.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return _cmd_check_config(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "audit":
        return _cmd_audit(args)
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    return _cmd_figures(args)


__all__ = ["SUITE_TRAINING_MODELS", "build_parser", "main"]
