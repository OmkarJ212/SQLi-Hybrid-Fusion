# Stage-0 Empirical Difficulty Probe Report (Spec v3.1 §4.1)

## Provenance
- **Generated (UTC):** `2027-01-01T09:29:05+00:00`
- **Spec Version:** `3.1`
- **Config Hash:** `a952eee6f1a79e9f1d084f6a8af3dfc87af2f572a78d5c8a54378ecd1703abe6`
- **Data Manifest Hash:** `c5fb4d434483e155a249c140ebb543b9a6996af1cb4bf352a9f23c951cb54e62`
- **Lexical Manifest Hash:** `e33b05862b4188381a5e5797bb2f6f8b73e936238346c3575f46684e665c7697`
- **B1_Lexical_Only Seeds (Standard):** `[42, 1337, 2026]`
- **LOFO Active Folds (Seed 42):** `['F1', 'F2', 'F4']`

## 1. Standard OOD Benchmark (PR-AUC / TPR@tau* / FPR@tau*)

| Model | D_val PR-AUC | T_unseen_tamper PR-AUC | T_unseen_domain PR-AUC | T_double_ood PR-AUC | T_double_ood Recall@1%FPR | T_double_ood TPR@tau* | T_double_ood FPR@tau* | T_double_ood ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0b_CharTFIDF_LR` | 0.9729 | 0.9859 | 0.9545 | 0.9349 | 0.8944 | 0.8956 | 1.07% | 0.0068 |
| `C2_B1_LightGBM` | 0.9997 | 1.0000 | 0.9890 | 0.9894 | 0.9500 | 1.0000 | 8.85% | 0.0170 |
| `B1_Lexical_Only` | 0.9998 +/- 0.0002 | 1.0000 +/- 0.0000 | 0.9888 +/- 0.0004 | 0.9836 +/- 0.0012 | 0.9341 +/- 0.0064 | 1.0000 | 8.35% +/- 0.73% | 0.0324 +/- 0.0017 |

## 2. Hard-Negative False Positive Rate at Frozen D_val tau* (`T_hard_neg`)

| Model | Overall FPR | H1_xss FPR | H2_http FPR | H3_english FPR |
|---|---:|---:|---:|---:|
| `B0b_CharTFIDF_LR` | 3.10% | 0.50% | 0.00% | 8.70% |
| `C2_B1_LightGBM` | 25.65% | 5.30% | 29.27% | 42.50% |
| `B1_Lexical_Only` | 59.05% +/- 1.88% | 91.73% +/- 4.14% | 29.37% +/- 0.18% | 55.07% +/- 2.97% |

## 3. Leave-One-Family-Out (LOFO) Generalization (Seed 42)

| Model | F1 PR-AUC | F1 TPR@tau* | F2 PR-AUC | F2 TPR@tau* | F4 PR-AUC | F4 TPR@tau* | Mean(F2,F4) PR-AUC | Mean(F2,F4) TPR@tau* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0b_CharTFIDF_LR` | 0.9533 | 0.9233 | 0.9282 | 0.9033 | 0.9601 | 0.9389 | 0.9442 | 0.9211 |
| `C2_B1_LightGBM` | 0.9913 | 1.0000 | 0.9881 | 1.0000 | 0.9911 | 1.0000 | 0.9896 | 1.0000 |
| `B1_Lexical_Only` | 0.9887 | 1.0000 | 0.9791 | 1.0000 | 0.9878 | 1.0000 | 0.9835 | 1.0000 |

## 4. Lexical Branch Diagnostics (k=30)

- **Constant-masked features (`sigma < 1e-6`):** `[{'index': 20, 'name': 'f20_decode_depth_norm', 'mean': 0.0, 'std': 0.0}, {'index': 23, 'name': 'f23_pct_valid_ratio', 'mean': 0.0, 'std': 0.0}, {'index': 25, 'name': 'f25_ws_obf_ratio', 'mean': 0.0, 'std': 0.0}]`

| Rank | Top `w_sql` Token | `w_sql` | Top `w_ben` Token | `w_ben` |
|---:|---|---:|---|---:|
| 1 | `select` | 6.6861 | `&` | 6.6223 |
| 2 | `null` | 6.4419 | `database` | 6.3800 |
| 3 | `where` | 5.6533 | `agent` | 6.1623 |
| 4 | `from` | 5.6262 | `grant` | 5.7092 |
| 5 | `like` | 5.6024 | `inner` | 5.3988 |
| 6 | `as` | 5.5800 | `head` | 5.1664 |
| 7 | `cast` | 5.4875 | `alter` | 4.6711 |
| 8 | `ifnull` | 5.4872 | `q` | 4.6711 |
| 9 | `nchar` | 5.4153 | `drop` | 4.1212 |
| 10 | `information_schema` | 5.4061 | `/` | 4.0191 |
| 11 | `"` | 5.3912 | `:` | 3.7520 |
| 12 | `mid` | 5.3628 | `lang` | 3.6739 |
| 13 | `table_schema` | 5.3238 | `next` | 3.6739 |
| 14 | `table_name` | 5.2769 | `on` | 3.6739 |
| 15 | `--` | 5.2002 | `patch` | 3.6739 |

## 5. Per-Tamper-Family Recall@tau* on `T_double_ood`

Full breakdown saved to `results/stage0_per_tamper.csv`.

| Tamper Family | Attacks | B0b_CharTFIDF_LR | C2_B1_LightGBM | B1_Lexical_Only |
|---|---:|---:|---:|---:|
| `F1_whitespace` | 271 | 0.8413 | 1.0000 | 1.0000 |
| `F2_comments` | 330 | 0.8939 | 1.0000 | 1.0000 |
| `F4_syntax_rewrite` | 299 | 0.9465 | 1.0000 | 1.0000 |

## 6. Gate 2 Pre-Registered Stage-0 Decision Verdict

- **Verdict:** **`PROCEED_STANDARD_HYBRID`**
- **Recommended Endpoint 1:** `T_double_ood_pr_auc`
- **Rule 1 (`promote_lofo_and_hard_neg`):** `False` (threshold `>= 0.985`; `B0b` tamper=0.9859457012708814, domain=0.9544546656883514, double_ood=0.9348633320424483)
- **Rule 2 (`stop_and_simplify`):** `False` (triggered_by=`[]`; thresholds: LOFO F2/F4 PR-AUC `>= 0.980`, Hard-Neg FPR `<= 0.020`, LOFO F2/F4 TPR@tau* `>= 0.95`)
