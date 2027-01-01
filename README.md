# SQLi Hybrid Fusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmkarJ212/SQLi-Hybrid-Fusion/blob/main/notebooks/colab_gpu_runner.ipynb)

Hybrid **overlap-aware language-mixture + delimiter-agnostic Aho-Corasick + fine-tuned Transformer gated fusion** detector for cross-domain and tamper-obfuscated SQL injection (`SQLi_Hybrid_Spec.md` `v3.1`).

- **Frozen Specification:** [`SQLi_Hybrid_Spec.md`](SQLi_Hybrid_Spec.md)
- **Repository & Versioning Contract:** [`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## Quickstart (Local Windows / Linux Dev)

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts
sqli-fusion check-config
sqli-fusion status
pytest
```

On a fresh local GPU machine (installing PyTorch as well):

```bash
python -m pip install -e ".[full,dev]"
```

## Quickstart (Google Colab GPU)

Click the **Open in Colab** badge above (or open [`notebooks/colab_gpu_runner.ipynb`](notebooks/colab_gpu_runner.ipynb)), switch **Runtime → Change runtime type → T4 GPU**, mount Google Drive, and run cells sequentially. The notebook installs `.[colab,dev]` (preserving Colab's pre-installed CUDA PyTorch) and stores heavy datasets/checkpoints on Drive via:

- `SQLI_DATA_DIR`
- `SQLI_ARTIFACTS_DIR`
- `SQLI_MANIFESTS_DIR`
- `SQLI_RESULTS_DIR`

---

## CLI Reference

| Command | Purpose |
|---|---|
| `sqli-fusion check-config` | Validate all 6 `v3.1` YAMLs, template quotas, and print deterministic `config_hash` |
| `sqli-fusion status` | List frozen manifests in `manifests/` and tracked run statuses in `artifacts/runs/` |
| `sqli-fusion audit --seed 42 [--dry-run]` | Step 1: label purge, admin template exclusion, trivial tamper audit, split/LOFO freeze |
| `sqli-fusion probe [--dry-run]` | Step 2: 5-fold OOF `k=30` lexical features + Stage-0 Char TF-IDF / B1 / LightGBM gate |
| `sqli-fusion train --suite {primary,descriptive,stage0,control} [--protocol std] [--resume] [--dry-run]` | Step 3–4: resumable training with atomic status/checkpointing |
| `sqli-fusion evaluate [--protocol std] [--dry-run]` | Step 5: Platt scaling, `C3` late stack, seed-averaged-delta bootstraps, Holm + NI gate |
| `sqli-fusion figures [--dry-run]` | Step 6: render exploratory `Fig. 1` and `Fig. 2` |

Thin numbered wrappers in `scripts/` (`01_audit_splits.py` .. `05_generate_figures.py`) delegate directly to the same CLI.

---

## 6-Step Execution & Milestone Checklist

- [x] **Architecture (`v0.1-architecture`):** Packaging, `v3.1` configs, provenance, CI, Colab runner, unit tests
- [x] **Step 1 (`v0.2-splits-frozen`):** Audit `insider` rows & `norm_hash` conflicts, exclude 14 admin templates, freeze splits & LOFO manifests, pin `nitvob/sqli-detector`
- [x] **Step 2 (`v0.3-stage0-gate`):** Extract OOF `k=30` lexical features & run Stage-0 Char TF-IDF LR difficulty gate (`B0b`, `B1`, `C2`, 3-fold LOFO → `PROCEED_STANDARD_HYBRID`)
- [x] **Step 3 (`v0.4-models-verified`):** Implement `B1/B2/H1/A1–A3/H2`, pass exact param-count tests, implement resumable trainer & bootstrap evaluator (`51/51` tests passing)
- [ ] **Step 4 (Colab T4 GPU):** Run 3-seed headline runs (`B2`, `H1`, `H2`), descriptive ladder (`A1–A3`, `C4`), `B0_Nitvob_Repro`, & hard-family LOFO (`F2`, `F4`)
- [ ] **Step 5:** Calibration, `C3_LateFusion_Stack`, seed-averaged-delta cluster bootstraps, Holm-Bonferroni & non-inferiority gate
- [ ] **Step 6 (`v1.0-viva-submission`):** Render `Fig. 1` (per-family/LOFO) and `Fig. 2` (regularized `H2` vs. unregularized `A3` gates)
