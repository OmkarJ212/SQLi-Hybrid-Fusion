# Repository & Implementation Architecture (`SQLi Hybrid Fusion`)

This document defines how the repository is structured, versioned, and executed across local Windows development and Google Colab GPU sessions without drift, lost runs, or Git bloat. All scientific parameters and invariants come directly from [`SQLi_Hybrid_Spec.md`](SQLi_Hybrid_Spec.md) (`v3.1 — FROZEN`).

---

## 1. Directory Map

```text
SQLi Hybrid Fusion/
├── .github/workflows/ci.yml         # Fast CPU CI: ruff, check-config, pytest
├── .gitattributes                   # LF line endings (CRLF for *.ps1), binary PNGs
├── .gitignore                       # Blocks data/, artifacts/, checkpoints, parquet
├── pyproject.toml                   # Installable src/ package & split extras
├── SQLi_Hybrid_Spec.md              # Frozen scientific specification (v3.1)
├── ARCHITECTURE.md                  # This engineering & versioning contract
├── README.md                        # Quickstart & CLI reference
├── configs/                         # Single source of truth for all hyperparameters
│   ├── paths.yaml                   # Default relative dirs + env-var override docs
│   ├── data.yaml                    # Non-admin templates, quotas, LOFO, tamper families
│   ├── features.yaml                # RFC norm, OOF Block A, AC counts, k=30 scaling
│   ├── training.yaml                # Unified BCE(pos_weight=2.0), diff-LR, seeds
│   ├── models.yaml                  # Declarative registry of all 13 models
│   └── evaluation.yaml              # Stage-0 gate, Holm-Bonferroni, NI margin, figures
├── src/sqli_fusion/                 # Installable Python package (zero sys.path hacks)
│   ├── __init__.py                  # __version__, SPEC_VERSION="3.1"
│   ├── __main__.py                  # `python -m sqli_fusion` entrypoint
│   ├── config.py                    # Typed loader, env overrides, hash, invariant checks
│   ├── provenance.py                # git_sha, run_id, atomic JSON, RunTracker, registry
│   ├── cli.py                       # Unified CLI: check-config, status, audit..figures
│   ├── data/                        # ingest, preprocess, splits, dataset
│   ├── features/                    # schema (frozen k=30), lexicons, lexical, tfidf
│   ├── models/                      # registry, components, architectures, external
│   ├── training/                    # losses, optim, checkpoint, trainer
│   └── evaluation/                  # calibration, metrics, bootstrap, figures
├── scripts/                         # Thin CLI wrappers (01_audit .. 05_figures)
├── notebooks/colab_gpu_runner.ipynb # Portable Colab GPU runner backed by Google Drive
├── manifests/                       # TRACKED (<50 KB JSON manifests & audits)
├── results/                         # TRACKED (registry.jsonl, CSV/MD tables, figures/)
├── tests/                           # Active config/provenance tests + stage stubs
├── data/                            # IGNORED (raw & processed datasets; Drive on Colab)
└── artifacts/                       # IGNORED (checkpoints, logits, scalers, run status)
```

---

## 2. Strict Git vs. Heavy-Artifact Boundary

| Tracked in Git | Ignored in Git (Stored Locally or on Google Drive) |
|---|---|
| `configs/*.yaml` | `data/` (Superviz26-SQL, XSS, CSIC2010, HTTPParams2015, AG News) |
| `src/`, `scripts/`, `tests/` | `artifacts/` (`*.pt`, `*.pth`, `*.parquet`, cached tensors, raw logits) |
| `notebooks/colab_gpu_runner.ipynb` | `*.tmp` atomic write staging files |
| `manifests/*.json` (split/tamper/LOFO/versions) | `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` |
| `results/registry.jsonl`, `*.md`, `*.csv`, `results/figures/*.png` | |

Rule: **Git stores code, configs, small provenance manifests, and final tables/figures. Never commit weights, parquets, or datasets.**

---

## 3. Dependency Extras (Fast CI & Safe Colab)

`pyproject.toml` splits dependencies so neither local dev nor Colab breaks:

- **Core (`pip install -e .`):** `pyyaml>=6.0` only — config validation, provenance, and CLI work in `<3s`.
- **`[dev]`:** `pytest>=8.0`, `ruff>=0.6` — used by GitHub Actions CI.
- **`[colab]`:** `transformers`, `pyahocorasick`, `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `seaborn`, `scipy`, `tqdm` — **intentionally omits `torch`** so Colab's pre-installed CUDA PyTorch is never clobbered.
- **`[full]`:** `[colab]` plus `torch>=2.3` for fresh local GPU machines.

---

## 4. Branching & SemVer Milestone Tags

Work on feature branches (`feat/<step-name>`) and merge to `main` only after CI (`ruff`, `check-config`, `pytest`) passes:

| Tag | Milestone | Gate Before Tagging |
|---|---|---|
| `v0.1-architecture` | Scaffolding, configs, provenance, CI, Colab runner | `check-config`, `ruff`, `pytest` pass |
| `v0.2-splits-frozen` | Step 1: label purge, admin exclusion, LOFO manifest | Gate 1 passes; `manifests/*.json` committed |
| `v0.3-stage0-gate` | Step 2: OOF `k=30` features + Stage-0 TF-IDF/B1/LGBM probe | Gate 2 decision logged in `manifests/` |
| `v0.4-models-verified` | Step 3: PyTorch models, unified loss, exact param tests | `test_models_shapes.py` passes (exact params) |
| `v1.0-viva-submission` | Steps 4–6: 3-seed runs, bootstrap tables, Fig. 1 & Fig. 2 | `results/` complete & reproducible from clean clone |

Colab always checks out an explicit branch or tag (`SQLI_GIT_REF`), never an untracked zip upload.

---

## 5. Cross-Platform Windows ↔ Colab Workflow & Resumability

- **Path Resolution:** Every script reads `configs/paths.yaml` overlaid with environment variables:
  - `SQLI_DATA_DIR` (also sets `raw/` and `processed/` beneath it)
  - `SQLI_ARTIFACTS_DIR`
  - `SQLI_MANIFESTS_DIR`
  - `SQLI_RESULTS_DIR`
- **Hash Parity:** `compute_config_hash(cfg)` hashes only `data`, `features`, `training`, `models`, and `evaluation` YAMLs — **never** `paths.yaml` — so Windows and Colab compute identical SHA-256 `config_hash` values.
- **Line Endings:** `.gitattributes` forces LF everywhere (`CRLF` only for `*.ps1`).
- **Deterministic Run IDs:** `run_id = "{protocol}__{model_id}__seed{seed}"` (e.g., `std__H2_Gated_Hybrid__seed42`).
- **Atomic Persistence & Resume:**
  - Every `status.json`, manifest JSON, and checkpoint writes to a sibling `.tmp`, calls `fsync`, and swaps via `os.replace`.
  - `RunTracker` tracks `PENDING -> RUNNING -> COMPLETED | FAILED` in `{artifacts_dir}/runs/{run_id}/status.json` stamped with `git_sha`, `git_dirty`, `spec_version`, `config_hash`, `data_manifest_hash`, and `lexical_manifest_hash`.
  - Completed runs append one immutable JSON line to `results/registry.jsonl`.
  - Passing `--resume` skips any run with `state == "COMPLETED"` and restarts interrupted runs from `last_state.pt`.

---

## 6. Shared-Code Anti-Drift Guarantees

- **Single Parameterized Hybrid Network:** `HybridSQLiNet` serves `H1_Symmetric_Concat`, `A1_GateOnly`, `A2_Gate_ModDrop`, `A3_Gate_ModDrop_Aux`, and `H2_Gated_Hybrid` via `configs/models.yaml` flags — zero copy-pasted model files.
- **Unified Loss & Schedule:** All trainable models pull `pos_weight: 2.0`, learning rates, warmup ratio, and seeds from `configs/training.yaml`.
- **Immutable Feature Schema:** `src/sqli_fusion/features/schema.py` locks all 30 feature names, indices (`8 + 10 + 12 = 30`), and strict key/finiteness validation in one place.
- **Automated Config Audit:** `validate_config()` runs inside `check-config`, CI, and every CLI stage — failing fast if any `v3.1` invariant drifts (e.g., Domain D template shortfall, `doubleencode` typo, wrong `AC` count, wrong `pos_weight`, or missing non-inferiority margin).
