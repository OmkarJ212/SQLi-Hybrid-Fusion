# SQLi Hybrid Fusion — Frozen Implementation Blueprint (`v3.1 — FROZEN`)

**Status:** `v3.1 — FROZEN (POST-CROSS-FAMILY AUDIT, GATE-FIRST EXECUTION)`  
**Architecture:** Hybrid Overlap-Aware Language-Mixture + Delimiter-Agnostic Aho-Corasick + Fine-Tuned Transformer Gated Fusion (`H2_Gated_Hybrid`)  
**Primary Benchmark:** `Superviz26-SQL` (Zenodo `19627322`/`21068333`, 4 MySQL Schemas: OurAirports [A], Sakila [B], AdventureWorks [C], Oracle HR [D]) + Hard-Negative Stress Suite (XSS + Complex Benign HTTP URLs + SQL-Adjacent Natural Language)  
**External Baseline:** `nitvob/sqli-detector` (`https://github.com/nitvob/sqli-detector` — commit SHA pinned in Step 1; if no pretrained weights are hosted, reproduced from its Kaggle `bert-base-uncased + TripletLoss + LogisticRegression` pipeline and labeled `B0_Nitvob_Repro`)  
**Hardware & Honest Wall-Clock Budget (Single 12–16 GB GPU, ~14 min / Transformer run, ~5.5 GB peak VRAM):**
- Stage-0 CPU Audit + Difficulty Gate (`B0b`, `B1`, `C2` + 4-fold LOFO): **~10 min** (runs **first**, before any GPU training)
- Main 3-seed Transformer ablation (`B2`, `H1`, `H2` × 3 seeds = 9 runs): **~2.1 hrs** (`126 min`)
- Descriptive 1-seed component ladder + raw control (`A1`, `A2`, `A3`, `C4` = 4 runs): **~0.9 hrs** (`56 min`)
- 2-fold hard-family LOFO (`B2`, `H1`, `H2` × 2 folds): **~1.4 hrs** (`84 min`, 6 runs) if exploratory 1-seed; **~4.2 hrs** (`252 min`, 18 runs, checkpointed across two ~2.1 hr sessions) if promoted to confirmatory 3-seed co-primary endpoint (**~2.8 hrs** / 12 runs if running 3 seeds on confirmatory `B2` & `H2` + 1 seed on descriptive `H1`).

---

## 1. Exact Supervised Dataset Splits, Label Hygiene & Zero-Leakage Invariants

### 1.1 Input Granularity, Label-Noise Purge & `insider` Row Audit
- All training, lexical extraction, and evaluation operate exclusively on **`user_inputs`** (parameter/payload granularity), **never** `full_query`.
- **Mandatory Pre-Split Data-Hygiene Audit (`scripts/audit_splits.py`):**
  1. **Exclude Non-SQLi `insider` Rows:** `Superviz26-SQL` includes `insider` attacks coming from direct database connections rather than web-parameter SQL injection. Inspect `user_inputs` for all `insider` rows, log exact row counts and sample values to `splits/data_audit.json`, and **exclude `insider` rows** so `label=1` strictly represents web-parameter SQLi payloads.
  2. **Deterministic Extraction:** Parse `user_inputs` (extracting scalar values from JSON lists/dicts in deterministic key-sorted order as parameter tuple $(p_1, \dots, p_M)$, stripping only JSON container delimiters and joining with ASCII space `0x20` to form $x_{\text{raw}}$). Apply Stage 1–3 RFC protocol canonicalization (§2.1) to produce $x_{\text{norm}}$, drop rows where $x_{\text{raw}}$ or $x_{\text{norm}}$ is empty/whitespace, and compute **`norm_hash = SHA256(x_norm)`**.
  3. **Cross-Label Contradiction Purge on `norm_hash` + Manual Short-Attack Noise Audit:** Because `sqlmap` emits payload-free connectivity-test probes and `Superviz26-SQL` removed label contradictions only on `full_query` (not `user_inputs`), a single benign `user_inputs` string can appear under both `label=0` and `label=1`, while unique payload-free probes can remain solely under `label=1`.
     - **Automated Collision Purge:** Globally identify and **DROP every `norm_hash` that occurs with both `label=0` and `label=1`** (never deduplicate `(norm_hash, label)` pairs while keeping conflicting labels). Log exact purged row and hash counts in `splits/data_audit.json`.
     - **Manual Residual-Noise Spot-Audit:** Because exact hash collisions miss unique payload-free probes, export a stratified sample of **200 short `label=1` rows** ($|x_{\text{norm}}| \le 25$ chars with zero SQL metacharacters `['";()=<>/*#-]` and zero $\mathcal{V}_{\text{SQL}}$ keywords) to `splits/suspicious_attack_audit.csv`, hand-inspect them, filter any metadata-identified connectivity-test `attack_stage` values, and log the estimated residual label-noise rate in `splits/data_audit.json`.

### 1.2 Solving the `Superviz26-SQL` Unsupervised Split Trap & Cross-Domain Admin Template Leak
- **Never** pair `split="train"` (benign-only unsupervised split) with `split="test"` attack rows. Draw **both** benign ($y=0$) and malicious ($y=1$) rows strictly from `Superviz26-SQL` `split="test"`:
  - **Source Domains (Train + Val + In-Domain Test):** Domain B (`Sakila`), Domain C (`AdventureWorks`), Domain D (`Oracle HR`).
  - **Held-Out Unseen Domain (Strictly Test Only):** Domain A (`OurAirports`) — 100% excluded from training, validation, feature scaling, OOF/full token log-odds counts, Platt calibration, and threshold selection.
  - `Superviz25-SQL` (`OurAirports`) is **excluded** completely to prevent Domain A duplication.
- **Global Exclusion of Shared Administrative Templates:** Per the `Superviz26-SQL` datasheet, Domains A–D contain `65`, `57`, `76`, and `46` templates respectively, of which **14 administrative templates are shared verbatim across all 4 schemas**. **Exclude all 14 administrative templates globally** before splitting (leaving `51`, `43`, `62`, and `32` domain-specific templates in A, B, C, and D respectively). Assert **0% template text/signature overlap** between Domain A and Domains B/C/D in `scripts/audit_splits.py`.

### 1.3 Zero-Leakage Partitioning & Leave-One-Family-Out (LOFO) Unseen-Obfuscation Protocol
1. **Tamper Mechanism Families (`sqlmap` exact names):**
   Group all observed `tamper_method` values into five mutually exclusive mechanism families:
   - *Family 1 — Whitespace Substitution:* `space2comment`, `space2plus`, `space2hash`, `space2mysqldash`, `space2morecomment`, `space2randomblank`, `multiplespaces`
   - *Family 2 — Inline/Versioned Comment Injection:* `randomcomments`, `versionedkeywords`, `versionedmorekeywords`, `halfversionedmorekeywords`, `modsecurityzeroversioned`, `modsecurityversioned`
   - *Family 3 — Encoding / Character Escaping:* `charencode`, `charunicodeencode`, `chardoubleencode`, `percentage`, `apostrophemask`, `unmagicquotes`
   - *Family 4 — Keyword / Operator / Syntax Rewriting:* `equaltolike`, `between`, `greatest`, `unionalltounion`, `commalesslimit`, `commalessmid`, `ifnull2ifisnull`
   - *Family 5 — Case Mutation & Un-tampered:* `randomcase`, `uppercase`, `lowercase`, `"none"`
   - **Empirical Trivial-Tamper Audit (Not Hand-Listed):** Because RFC Stage 2–3 canonicalization (percent-decoding, whitespace collapsing, lowercasing) may erase not only `randomcase`/`uppercase`/`lowercase`/`charencode`/`chardoubleencode` but also `multiplespaces`, `space2randomblank`, etc., `scripts/audit_splits.py` empirically audits **every** `tamper_method` by comparing `x_norm` before vs. after tampering (or matching canonicalized attack strings against untampered `"none"` payloads of the same `attack_technique`). Every `tamper_method` with normalization-erasure rate $\ge 80\%$ is automatically flagged as **RFC-Canonicalized (Trivial)** in `splits/tamper_audit.json`, reported separately, and never credited as a "hard unseen obfuscation."
2. **Two Complementary Obfuscation Evaluation Protocols:**
   - **Protocol A — Leave-One-Family-Out (`T_lofo`, Frozen in `splits/lofo_manifest.json`):** To eliminate within-family sibling leakage, hold out an **entire non-trivial mechanism family** $f$ from training and validation and evaluate exclusively on unseen family $f$:
     - **Exact Fold Construction (Frozen in `splits/lofo_manifest.json`):**
       - `D_train_f` ($N=30{,}000$, `20k:10k`, 2:1): Domains B, C, D (`10k` each), templates $Q^{(d)}_{\text{train}}$, all tampers **excluding** family $f$.
       - `D_val_f` ($N=6{,}000$, `5.4k:600`, 9:1): Domains B, C, D (`2k` each), templates $Q^{(d)}_{\text{val}}$, same non-$f$ tamper set with **strictly disjoint `attack_id`s** from `D_train_f` and **0% family-$f$ tampers** (zero leakage into early stopping or $\tau^*_f$).
       - `T_lofo_f` ($N=9{,}000$, `8.1k:900`, exact 9:1): Unseen **Domain A (`OurAirports`)** benign pool $A^{\text{ben}}_2$ (`22` templates, `8,100` benign, disjoint from $A^{\text{ben}}_1, A^{\text{ben}}_3$) + Domain A attacks exclusively from held-out family $f$ (`900` malicious). *(In-domain B/C/D $Q_{\text{test}}$ family-$f$ attacks are logged as a secondary diagnostic.)*
     - **Composite LOFO Endpoint:** Unweighted mean across the two hard unseen families untouched by RFC canonicalization (**F2: Comments** and **F4: Syntax Rewrite**):
       $$\text{PR-AUC}_{\text{LOFO}} = \frac{1}{2}\Big(\text{PR-AUC}(T_{\text{lofo, F2}}) + \text{PR-AUC}(T_{\text{lofo, F4}})\Big)$$
     - **Seed Budget:** Run full **4-fold LOFO** (F1, F2, F3, F4) on fast models (`B0b_CharTFIDF_LR`, `B1_Lexical_Only`, `C2_B1_LightGBM`, <5 min). On GPU Transformers, run **all 3 seeds (`42, 1337, 2026`)** on the 2 hard folds (`F2`, `F4`) whenever `T_lofo` is promoted to co-primary endpoint (`B2`, `H1`, `H2` × 2 folds × 3 seeds = 18 runs, ~4.2 hrs across two checkpointed sessions; or 12 runs / ~2.8 hrs for confirmatory `B2` & `H2` + 1-seed `H1` descriptive). If `T_lofo` remains secondary, run seed `42` (6 runs, ~1.4 hrs) as an exploratory check.
   - **Protocol B — Family-Stratified Joint OOD Matrix (`T_unseen_tamper`, `T_unseen_domain`, `T_double_ood`):** For the 3-seed primary ablation table, deterministically assign per family (seed `42`, frozen to `splits/tamper_manifest.json`): $\mathcal{T}_{\text{train}}$ ($\approx 60\%$ + `"none"`), $\mathcal{T}_{\text{val}}$ ($\approx 15\text{--}20\%$), $\mathcal{T}_{\text{test\_unseen}}$ ($\approx 20\text{--}25\%$), strictly satisfying $\mathcal{T}_{\text{train}} \cap \mathcal{T}_{\text{val}} \cap \mathcal{T}_{\text{test\_unseen}} = \emptyset$.
3. **Strict Pairwise `query_template_id` (Exact Integer Quotas) & Three-Way `attack_id` Isolation:**
   After excluding the 14 shared administrative templates, exact non-admin template counts are **A: 51, B: 43, C: 62, D: 32**. Partition unique `query_template_id`s per source domain via deterministic `GroupShuffleSplit` (seed `42`) using exact integer allocations so every single domain clears its benign quota at cap `400`:
   - **Domain B (`43`):** $Q^{(B)}_{\text{train}} = 28$, $Q^{(B)}_{\text{val}} = 6$, $Q^{(B)}_{\text{test}} = 9$ (cap 400 yields up to `11,200 / 2,400 / 3,600` vs. needed `6,667 / 1,800 / 2,700`)
   - **Domain C (`62`):** $Q^{(C)}_{\text{train}} = 40$, $Q^{(C)}_{\text{val}} = 9$, $Q^{(C)}_{\text{test}} = 13$ (cap 400 yields up to `16,000 / 3,600 / 5,200`)
   - **Domain D (`32`):** $Q^{(D)}_{\text{train}} = 20$, $Q^{(D)}_{\text{val}} = 5$, $Q^{(D)}_{\text{test}} = 7$ (cap 400 yields up to `8,000 / 2,000 / 2,800` vs. needed `6,667 / 1,800 / 2,700`)
   $$Q^{(d)}_{\text{train}} \cap Q^{(d)}_{\text{val}} = Q^{(d)}_{\text{train}} \cap Q^{(d)}_{\text{test}} = Q^{(d)}_{\text{val}} \cap Q^{(d)}_{\text{test}} = \emptyset$$
   $$\mathcal{I}^{\text{attack}}_{\text{train}} \cap \mathcal{I}^{\text{attack}}_{\text{val}} = \mathcal{I}^{\text{attack}}_{\text{train}} \cap \mathcal{I}^{\text{attack}}_{\text{test}} = \mathcal{I}^{\text{attack}}_{\text{val}} \cap \mathcal{I}^{\text{attack}}_{\text{test}} = \emptyset$$
4. **Symmetric `norm_hash` Deduplication & Disjoint Domain A Benign Pools:**
   - Deduplicate `norm_hash` within each `(domain, query_template_id)` group after the cross-label contradiction purge (§1.1).
   - Enforce **0% `norm_hash` overlap** between `D_train` and `D_val`.
   - Partition Domain A's 51 non-admin benign `query_template_id`s (and `norm_hash`es) into **three strictly pairwise-disjoint benign pools** ($A^{\text{ben}}_1 \approx 22$ templates, $A^{\text{ben}}_2 \approx 22$ templates, $A^{\text{ben}}_3 \approx 7$ templates):
     $$A^{\text{ben}}_1 \to \texttt{T\_unseen\_domain}, \quad A^{\text{ben}}_2 \to \texttt{T\_double\_ood}, \quad A^{\text{ben}}_3 \to \texttt{T\_hard\_neg}\text{ (H3)}, \quad A^{\text{ben}}_i \cap A^{\text{ben}}_j = \emptyset \;\forall i \neq j$$
   - Report both full deduplicated test-slice metrics **and** a symmetric zero-overlap audit (`norm_hash` $\notin$ `D_train`) across all three OOD slices.

### 1.4 Exact Subsampling Plan, Realistic Template Caps & Feasibility Fallback

| Split Name | Domains | Tampers | Templates / Benign Pool | Benign ($y=0$) | Malicious ($y=1$) | Total $N$ | Ratio ($0{:}1$) | Role |
|---|---|---|---|---:|---:|---:|---|---|
| **`D_train`** | B, C, D (10k each) | $\mathcal{T}_{\text{train}}$ | $Q_{\text{train}}$ (28/40/20 tmpl) | 20,000 | 10,000 | **30,000** | 2 : 1 | Training, OOF/full log-odds & scaler fit |
| **`D_val`** | B, C, D (2k each) | $\mathcal{T}_{\text{val}}$ | $Q_{\text{val}}$ (6/9/5 tmpl) | 5,400 | 600 | **6,000** | 9 : 1 | Early stopping (PR-AUC), $\tau^*$ @ 1.0% FPR, Platt fit |
| **`T_unseen_tamper`** | B, C, D (3k each) | $\mathcal{T}_{\text{test\_unseen}}$ | $Q_{\text{test}}$ (9/13/7 tmpl) | 8,100 | 900 | **9,000** | 9 : 1 | Test 1: Held-out tampers (in-domain) |
| **`T_unseen_domain`** | **A** (OurAirports) | $\mathcal{T}_{\text{train}}$ | $A^{\text{ben}}_1$ (22 tmpl) + A attacks | 8,100 | 900 | **9,000** | 9 : 1 | Test 2: Cross-domain shift (seen tampers) |
| **`T_double_ood`** | **A** (OurAirports) | $\mathcal{T}_{\text{test\_unseen}}$ | $A^{\text{ben}}_2$ (22 tmpl) + A attacks | 8,100 | 900 | **9,000** | 9 : 1 | Test 3: Simultaneous unseen domain + tamper |
| **`T_lofo_F2 / F4`** | **A** (OurAirports) | Held-out F2 / F4 | $A^{\text{ben}}_2$ (22 tmpl) + A F2/F4 attacks | 8,100 | 900 | **9,000** | 9 : 1 | Test 3b: Unseen mechanism-family LOFO (frozen manifest) |
| **`T_hard_neg`** | External + $A^{\text{ben}}_3$ | N/A | Disjoint H1/H2/H3 ($A^{\text{ben}}_3$: 7 tmpl) | 3,000 | 0 | **3,000** | 1 : 0 | Test 4: Zero-Shot Hard-Negative FPR Stress |

**Realistic Stratification Caps & Mandatory Feasibility Protocol (`scripts/audit_splits.py`):**
- Default caps: $\le 50$ rows per `attack_id` and **$\le 400$ rows per `query_template_id`** (reflecting the true non-admin template counts: 51 / 43 / 62 / 32 across A / B / C / D).
- `scripts/audit_splits.py` MUST log and print the **exact number of distinct `query_template_id`s and `attack_id`s** realized in every `(domain, split, class)` cell in `splits/split_manifest.json` (reported directly in the thesis/paper).
- If any cell falls short of quota, apply this strictly ordered fallback:
  1. Relax per-`attack_id` cap: $50 \to 100 \to \infty$ (keeping 3-way `attack_id` disjointness).
  2. Relax per-`query_template_id` cap: $400 \to 800 \to \infty$ (keeping 3-way template disjointness).
  3. Proportionally downscale that split's total $N$ while holding exact class ratios (`2:1` train, `9:1` val/test) and equal domain weighting.
- **Hard Invariant:** Disjointness constraints on `tamper_method`, `attack_id`, `query_template_id`, cross-label `norm_hash` purge, and Domain A pools are **NEVER** relaxed.

### 1.5 Zero-Shot Hard-Negative Test Slice (`T_hard_neg`, $N = 3,000$, All $y = 0$)
Every row is verified non-SQLi ($y=0$), deduplicated via `norm_hash` against `D_train`/`D_val`, and strictly unseen during lexicon/feature design:
1. **Stratum H1 — Non-SQLi Attack Payloads (XSS, $n = 1,000$):** Randomly sampled (seed `42`) from pinned Kaggle XSS dataset (`syedsaqlainhussain/cross-site-scripting-xss-dataset-for-deep-learning`, `Label == 1`).
2. **Stratum H2 — Complex Benign HTTP URLs & Query Parameters ($n = 1,000$):** Sampled strictly from ground-truth benign labels (`label == 0`, zero regex pre-filtering): 500 parsed multi-parameter query strings/paths from **CSIC 2010 Normal Traffic** (`normalTrafficTest.txt`) + 500 benign structured HTTP parameters from pinned **HTTPParams2015 / ECML-PKDD benign corpus**.
3. **Stratum H3 — SQL-Adjacent Benign Natural Language ($n = 1,000$):** Naturally occurring benign English text (zero synthetic sentences) containing $\ge 1$ SQL homonym (`select`, `from`, `where`, `order`, `group`, `union`, `update`, `drop`, `table`, `or`, `and`, `'`), drawn from disjoint Domain A benign pool $A^{\text{ben}}_3$ and supplemented (if $<1,000$) from pinned **AG News** (`test` split, seed `42`).

---

## 2. Exact Normalization Pipeline & Lexical Feature Math ($k = 30$)

### 2.1 Non-Oracle RFC Protocol-Standard Canonicalization (Strictly 4 Stages + Tokenization)
**Anti-Leakage Invariant:** **NO** MySQL versioned-comment unwrapping (`/*!...*/`), **NO** block-comment stripping (`/*...*/`), **NO** `x_elide` stream, **NO** `x_shadow` Hex/`CHAR()` decoding, and **NO** IIS `%u` or `+`-to-space mutations.

Given raw canonical string $s_0 = x_{\text{raw}}$ (truncated at $L_{\max,\text{lex}} = 4096$ bytes):
1. **Stage 0 — Raw Telemetry Capture (Pre-Mutation on $s_0$):**
   Compute $L_0 = |s_0|$, raw byte Shannon entropy $H_{\text{raw}}$, valid RFC 3986 percent-triplet count $c_{\text{pct\_valid}}$ (`%[0-9A-Fa-f]{2}`), malformed RFC 3986 percent count $c_{\text{pct\_bad}}$ (`%(?![0-9A-Fa-f]{2})`), and alphabetic case-alternation rate:
   $$\rho_{\text{case}} = \frac{1}{\max(1, L_{\alpha} - 1)} \sum_{i=1}^{L_{\alpha}-1} \mathbb{I}\!\big[\text{isUpper}(\alpha_i) \neq \text{isUpper}(\alpha_{i+1})\big]$$
2. **Stage 1 — Unicode NFKC Folding & Invisible/Null Stripping (Strictly BEFORE Decoding):**
   Apply `unicodedata.normalize("NFKC", s)`. Strip `\x00` and Unicode format characters (`Cf`: `U+200B..U+200D`, `U+FEFF`, `U+00AD`), recording stripped count $c_{\text{inv}}$.
3. **Stage 2 — Bounded RFC 3986 Percent-Decoding & Strict Semicolon-Terminated HTML Entity Decoding ($R_{\max} = 2$):**
   For $r = 1, 2$:
   - Apply `urllib.parse.unquote` (RFC 3986; leaves `+` intact).
   - Decode **strictly semicolon-terminated** HTML character references matching `&(?:#\d{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z]{2,12});` via regex callback calling `html.unescape` (preserves `?a=1&not=2&reg=us&copy=1`).
   - Break immediately if unchanged. Record exact decode depth $r_{\text{dec}} \in \{0, 1, 2\}$.
4. **Stage 3 — Whitespace Audit, Canonicalization & Case Folding:**
   Count non-ASCII-space whitespace characters (`\t`, `\n`, `\r`, `\v`, `\f`, `\xa0`) as $c_{\text{ws\_obf}}$ and total whitespace characters as $c_{\text{ws\_total}}$. Collapse `[\s\x0b\x0c\xa0]+` to a single ASCII space `0x20`, `.strip()`, and `.lower()` to produce **$x_{\text{norm}}$**.
5. **Stage 4 — Budgeted Per-Parameter WordPiece Tokenization for BERT ($L_{\max} = 192$, Dynamic Batch Padding):**
   - Single-parameter strings: tokenize $x_{\text{norm}}$ with `bert-base-uncased`; if length $> 190$ content tokens, retain `[CLS] + t[:128] + t[-62:] + [SEP]` ($192$ tokens).
   - Multi-parameter JSON dicts/lists $(p_1, \dots, p_M)$ exceeding $190$ content tokens: assign base budget $b_m = \lfloor 190 / \min(M, 190) \rfloor$, redistribute unused tokens from short parameters proportionally across oversized parameters (guaranteeing $\sum_{m=1}^{M} b_m \le 190$), and take head+tail (`ceil(0.67*b_m)` head + `floor(0.33*b_m)` tail) within each oversized parameter.
   - Pad dynamically per mini-batch to $\min(192, \max_{i \in \text{batch}} L_i)$.

### 2.2 Exact Lexical Feature Vector ($\mathbf{f}(x) = [f_0, \dots, f_{29}]^\top \in \mathbb{R}^{30}$)

#### Block A: Out-of-Fold Overlap-Penalized SQL / Benign-Parameter Mixture Scores ($8$ dims: $f_0 \dots f_7$)
Tokenize $x_{\text{norm}}$ via deterministic regex (`/*!` strictly ordered before `/*`):
$$\mathcal{R}_{\text{tok}} = \texttt{<=|>=|<>|!=|\|\||&&|--|/\*!|/\*|\*/|://|[a-z\_][a-z0-9\_]*|\d+(?:\.\d+)?|[^\s\w]}$$
yielding $T(x_{\text{norm}}) = (t_1, \dots, t_m)$, $m = |T(x_{\text{norm}})|$, $\epsilon = 10^{-8}$.

Static protocol-standard base lexicons (**zero XSS/JS tokens**):
- $\mathcal{V}_{\text{SQL}}$ ($|\mathcal{V}_{\text{SQL}}| = 140$): Standard ANSI/MySQL keywords, functions, and SQL operators.
- $\mathcal{V}_{\text{HTTP}}$ ($|\mathcal{V}_{\text{HTTP}}| = 85$): Standard RFC HTTP/URI/REST parameter vocabulary. *(Methodological honesty note: on `Superviz26-SQL`, benign `D_train` rows come from DB value wordlists rather than live HTTP logs; therefore $P_{\text{ben}}(t)$ empirically estimates **benign parameter-wordlist** token frequencies while $\mathcal{V}_{\text{HTTP}}$ supplies static protocol vocabulary — do NOT over-claim an empirical "HTTP language model.")*
- $\mathcal{V}_{\text{OVR}} = \{=, \_, -, ., /, (, ), ,, +, \%, :, ;, ', ", *, \#\}$.

**Mandatory Out-of-Fold (OOF) Target-Encoding Hygiene (Zero In-Sample Leakage on `D_train`):**
Let $\mathcal{V} = \mathcal{V}_{\text{SQL}} \cup \mathcal{V}_{\text{HTTP}} \cup \mathcal{V}_{\text{OVR}}$.
- **When featurizing `D_train`:** Partition `D_train` into 5 folds via `StratifiedGroupKFold` grouped by `(query_template_id, attack_id)` (seed `42`). For every row $x \in \text{fold } q$, compute token counts $c^{(-q)}_{\text{mal}}(t), c^{(-q)}_{\text{ben}}(t)$ strictly from the **other 4 folds** (`D_train \ fold q`).
- **When featurizing `D_val` and all test slices:** Compute $c_{\text{mal}}(t), c_{\text{ben}}(t)$ on full `D_train`.

With symmetric Laplace smoothing ($\beta = 1.0$):
$$P_{\text{SQL}}(t) = \frac{c_{\text{mal}}(t) + 1}{\sum_{u \in \mathcal{V}} c_{\text{mal}}(u) + |\mathcal{V}|}, \qquad P_{\text{ben}}(t) = \frac{c_{\text{ben}}(t) + 1}{\sum_{u \in \mathcal{V}} c_{\text{ben}}(u) + |\mathcal{V}|}$$
$$\gamma(t) = \frac{|P_{\text{SQL}}(t) - P_{\text{ben}}(t)|}{P_{\text{SQL}}(t) + P_{\text{ben}}(t) + \epsilon}, \quad w_{\text{SQL}}(t) = \gamma(t)\max\!\left(0, \ln\frac{P_{\text{SQL}}(t)}{P_{\text{ben}}(t)}\right), \quad w_{\text{ben}}(t) = \gamma(t)\max\!\left(0, \ln\frac{P_{\text{ben}}(t)}{P_{\text{SQL}}(t)}\right)$$
(For $t \notin \mathcal{V}$, $w_{\text{SQL}}(t) = w_{\text{ben}}(t) = 0$.) Define $S_{\text{SQL}}(x) = \frac{1}{m+\epsilon}\sum_{i=1}^m w_{\text{SQL}}(t_i)$, $S_{\text{ben}}(x) = \frac{1}{m+\epsilon}\sum_{i=1}^m w_{\text{ben}}(t_i)$, and $M_{\text{LLR}}(x) = \sum_{i=1}^m (w_{\text{SQL}}(t_i) - w_{\text{ben}}(t_i))$.

- $f_0 = \ln(1 + S_{\text{SQL}}(x))$
- $f_1 = \ln(1 + S_{\text{ben}}(x))$
- $f_2 = R_{\text{mix}}(x) = \dfrac{S_{\text{SQL}}(x) + 0.50}{S_{\text{SQL}}(x) + S_{\text{ben}}(x) + 1.00} \in (0, 1)$ (Beta$(1,1)$ shrinkage)
- $f_3 = \text{sign}(M_{\text{LLR}}(x))\ln(1 + |M_{\text{LLR}}(x)|)$
- $f_4 = \ln\!\left(1 + \max_{1 \le j \le \max(1, m - 7)} \dfrac{1}{\max(1, \min(8, m))} \sum_{i=j}^{\min(m, j + 7)} w_{\text{SQL}}(t_i)\right)$ ($0$ if $m=0$)
- $f_5 = \rho_{\text{ovr}}(x) = \dfrac{1}{m + \epsilon}\sum_{i=1}^{m}\mathbb{I}[t_i \in \mathcal{V}_{\text{OVR}}]$
- $f_6 = \rho_{\text{ovr}|\text{SQL}}(x) = \dfrac{\sum_{i=1}^{m}\mathbb{I}[t_i \in \mathcal{V}_{\text{OVR}}]\cdot\mathbb{I}\big[\exists\,\delta \in \{-2,-1,1,2\}: w_{\text{SQL}}(t_{i+\delta}) > 1.0\big]}{\max\!\big(1, \sum_{i=1}^{m}\mathbb{I}[t_i \in \mathcal{V}_{\text{OVR}}]\big)}$
- $f_7 = H_{\text{mix}}(x) = -R_{\text{mix}}\log_2(R_{\text{mix}}) - (1 - R_{\text{mix}})\log_2(1 - R_{\text{mix}}) \in [0, 1]$

#### Block B: Delimiter-Agnostic Aho-Corasick Multi-Pattern Risk Vector ($10$ dims: $f_8 \dots f_{17}$)
Compile a single deterministic `pyahocorasick` automaton $\mathcal{A}$ over **$P = 175$ lowercase SQL signatures** across **5 disjoint SQL risk categories** $C_1 \dots C_5$ ($|C_1|=35, |C_2|=40, |C_3|=35, |C_4|=35, |C_5|=30$; zero XSS signatures; integer weights $\omega_p \in \{1.0, 2.0, 3.0\}$):

| Cat. | SQL Risk Class | $|C_c|$ | Representative Atomic Patterns ($\omega_p \in \{1.0, 2.0, 3.0\}$) |
|---|---|---:|---|
| $C_1$ | Union, Stacked Queries & DML/DDL | 35 | `union` (2.0), `select` (1.0), `outfile` (3.0), `dumpfile` (3.0), `load_file(` (3.0), `;drop` (3.0), `;select` (3.0), `insert` (1.0), `delete` (1.0), `truncate` (2.0) |
| $C_2$ | Boolean / Logic & Clause Primitives | 40 | `1=1` (3.0), `1=0` (2.0), `true` (1.0), `having` (2.0), `rlike` (3.0), `regexp` (2.0), `between` (1.0), `greatest(` (2.0), `xor` (2.0), `isnull(` (2.0), `coalesce(` (2.0) |
| $C_3$ | Time-Based & Error-Based Blind Primitives | 35 | `sleep(` (3.0), `benchmark(` (3.0), `extractvalue(` (3.0), `updatexml(` (3.0), `waitfor` (3.0), `pg_sleep(` (3.0), `floor(rand(` (3.0), `elt(` (2.0), `make_set(` (2.0), `exp(~` (3.0) |
| $C_4$ | Schema Exfiltration & System Functions | 35 | `information_schema` (3.0), `@@version` (3.0), `group_concat(` (3.0), `database()` (3.0), `version()` (2.0), `table_name` (2.0), `column_name` (2.0), `unhex(` (2.0), `char(` (2.0), `concat(` (2.0) |
| $C_5$ | Intact Comment, Terminator & Quote-Break Cues | 30 | `/*!` (3.0), `/**/` (2.0), `/*` (2.0), `*/` (2.0), `--` (2.0), `#` (1.0), `';` (3.0), `')` (2.0), `")` (2.0), `'%` (2.0), `0x` (1.0) |

Run $\mathcal{A}$ in a single $O(|x_{\text{norm}}| + z)$ pass on $x_{\text{norm}}$. For pure alphabetic keywords of length $\le 6$, enforce an **alphabetic-only boundary check** (`not prev_char.isalpha() and not next_char.isalpha()`) so `"reunion"`/`"selection"` are rejected while `/*!0union` and `/*!50000select` still match. For each $c \in \{1, \dots, 5\}$:
- $f_{7+c}$ ($f_8 \dots f_{12}$): $A^{\text{sum}}_c(x) = \ln\!\left(1 + \sum_{p \in \mathcal{H}_c(x_{\text{norm}})} \omega_p\right)$
- $f_{12+c}$ ($f_{13} \dots f_{17}$): $A^{\text{cov}}_c(x) = \dfrac{|\text{set}(\mathcal{H}_c(x_{\text{norm}}))|}{|C_c|} \in [0, 1]$

#### Block C: Protocol-General Structural, Entropy & Normalization-Delta Features ($12$ dims: $f_{18} \dots f_{29}$)
- $f_{18} = \ln(1 + L_0)$ (log raw byte length of $s_0$)
- $f_{19} = \dfrac{|L_0 - |x_{\text{norm}}||}{\max(1, L_0)}$ (RFC normalization compression ratio)
- $f_{20} = \dfrac{r_{\text{dec}}}{2.0} \in [0, 1]$ (normalized RFC recursive decode depth)
- $f_{21} = H_{\text{raw}}$ (Shannon byte entropy of $s_0$)
- $f_{22} = \rho_{\text{case}} \in [0, 1]$ (alphabetic case-alternation rate on $s_0$)
- $f_{23} = \dfrac{3\,c_{\text{pct\_valid}}}{\max(1, L_0)}$ (valid RFC 3986 `%XX` byte ratio on $s_0$)
- $f_{24} = \dfrac{c_{\text{pct\_bad}} + c_{\text{inv}}}{\max(1, L_0)}$ (RFC 3986 malformed `%` + invisible/null char ratio on $s_0$)
- $f_{25} = \dfrac{c_{\text{ws\_obf}}}{\max(1, c_{\text{ws\_total}})}$ (non-ASCII-space whitespace ratio)
- $f_{26} = \rho_{\text{max\_tok}} = \dfrac{\max_{u \in \text{re.findall}(\texttt{[A-Za-z0-9+/=.\_-]+}, s_0)} |u|}{\max(1, L_0)} \in [0, 1]$ (longest contiguous token fraction on $s_0$; $0$ if no match)
- $f_{27} = (c(\text{'}) \bmod 2) + (c(\text{"}) \bmod 2) + \dfrac{|c(\text{(}) - c(\text{)})|}{\max(1, c(\text{(}) + c(\text{)}))}$ (quote parity + parenthesis imbalance on $x_{\text{norm}}$)
- $f_{28} = \dfrac{1}{\max(1, L_0)} \sum_{i=1}^{L_0} \mathbb{I}[s_{0,i} \notin \texttt{[A-Za-z0-9\s]}]$ (raw non-alphanumeric symbol density on $s_0$)
- $f_{29} = \dfrac{\sum_{i=1}^{N_{\alpha}} \mathbb{I}[|\text{tok}_{\alpha,i}| \le 2]}{\max(1, N_{\alpha})} \in [0, 1]$ where $\text{tok}_\alpha = \text{re.findall}(\texttt{[a-z]+}, x_{\text{norm}})$ (short alphabetic fragment ratio)

**Exact Lexical Dimension:** $k = 8 + 10 + 12 = \mathbf{30}$ ($f_0 \dots f_{29}$).

### 2.3 Non-Collapsing Train-Only Feature Scaling & Safe Constant-Feature Masking
Fit mean $\mu_j$ and std $\sigma_j$ strictly on `D_train` (after OOF Block A featurization):
$$m_j = \mathbb{I}[\sigma_j \ge 10^{-6}], \qquad \tilde{f}_j(x) = m_j \cdot 5.0 \cdot \tanh\!\left(\frac{f_j(x) - \mu_j}{5.0 \cdot \max(\sigma_j,\; 0.05)}\right) \in (-5.0,\; 5.0)$$
- **Log-and-Mask (No Crashing Assert):** If any rare feature (e.g., $f_{24}$) has $\sigma_j < 10^{-6}$ on `D_train`, do **not** crash training; log a clear warning listing masked feature indices in `artifacts/lexical/scaler_stats.json` and multiply by $m_j = 0$ across train, val, and test so dead inputs never inject untrained test-time noise.
- **No Cross-Feature Tabular `LayerNorm(30)`:** Use independent learnable per-feature `ElementwiseAffine(30)` ($\mathbf{w}_{\text{in}} \odot \tilde{\mathbf{f}} + \mathbf{b}_{\text{in}}$, init $\mathbf{1}, \mathbf{0}$) prior to `Linear(30, 128)`.

---

## 3. Exact PyTorch Fusion Architecture, Matched Loss & Hyperparameters

### 3.1 Exact Layer Specification & Verified Tensor Shapes (`H2_Gated_Hybrid`)
Let $B$ = batch size, $L \le 192$ = dynamically padded WordPiece length, $k = 30$, $d_1 = d_2 = 128$.

```text
INPUT TENSORS
├── input_ids      : [B, L]     (torch.int64, WordPiece IDs of x_norm, L <= 192)
├── attention_mask : [B, L]     (torch.int64, 1=token, 0=pad)
└── lex_feats      : [B, 30]    (torch.float32, Masked Train-only Mean/Std + 5*tanh(z/5))

BRANCH 1: TRANSFORMER SEMANTIC ENCODER + BOTTLENECK (d1 = 128)
├── BertModel("bert-base-uncased")                       [109,482,240 params]
│   └── last_hidden_state H                : [B, L, 768]
├── MaskedAttentionPool                                  [98,560 params]
│   ├── Linear(768, 128) -> Tanh           : [B, L, 128]
│   ├── Linear(128, 1, bias=False)         : [B, L, 1]
│   ├── MaskedSoftmax(dim=1, mask=0 -> -inf): [B, L, 1]
│   └── Weighted sum: sum_t (a_t * H_t)    -> e_bert : [B, 768]
├── Bottleneck Block                                     [232,064 params]
│   ├── LayerNorm(768) -> Dropout(0.20)    : [B, 768]
│   ├── Linear(768, 256) -> GELU           : [B, 256]
│   ├── LayerNorm(256) -> Dropout(0.20)    : [B, 256]
│   └── Linear(256, 128) -> LayerNorm(128) -> h_bert : [B, 128]

BRANCH 2: LEXICAL RESIDUAL MLP (k = 30 -> d2 = 128)      [37,564 params]
├── ElementwiseAffine(30) [w*x + b]        : [B, 30]
├── Linear(30, 128) -> GELU                : [B, 128]
├── LayerNorm(128) -> Dropout(0.15)        -> u1 : [B, 128]
├── Residual Block
│   ├── Linear(128, 128) -> GELU           : [B, 128]
│   ├── Dropout(0.15) -> Linear(128, 128)  : [B, 128]
│   └── Add(u1) -> LayerNorm(128)          -> h_lex  : [B, 128]

AUXILIARY HEADS (TRAIN ONLY — TAPPED STRICTLY BEFORE MODALITY DROPOUT) [258 params]
├── Aux BERT Head    : Linear(128, 1)(h_bert) -> z_bert : [B, 1]
└── Aux Lexical Head : Linear(128, 1)(h_lex)  -> z_lex  : [B, 1]

SAMPLE-ADAPTIVE STRICTLY CONVEX GATED FUSION             [49,920 params]
├── Modality Dropout (Training only; per-sample categorical draw)
│   ├── P(both active) = 0.70 : use learned gate g = g_raw
│   ├── P(drop_bert)   = 0.20 : override g <- 0 (routes 100% h_lex)
│   └── P(drop_lex)    = 0.10 : override g <- 1 (routes 100% h_bert)
├── Gate Network (computed on unmasked h_bert, h_lex)
│   ├── z_cat = concat([h_bert, h_lex], dim=-1)    : [B, 256]
│   ├── Linear(256, 128) -> LayerNorm(128) -> GELU : [B, 128]
│   ├── Dropout(0.15) -> Linear(128, 128, bias_init=0) : [B, 128]
│   └── Sigmoid -> g_raw (override 0/1 if mod-dropped) -> g : [B, 128]
├── Strictly Convex Gated Fusion
│   └── h_fused = LayerNorm(g * h_bert + (1 - g) * h_lex) : [B, 128]
└── Primary Classification Head                          [8,321 params]
    └── Dropout(0.20) -> Linear(128, 64) -> GELU -> Linear(64, 1) -> z_fused : [B, 1]
```

**Verified Exact Trainable Parameter Counts:**
- `B1_Lexical_Only`: **45,885** total parameters
- `B2_BERT_Retrained`: **99,329** new parameters (+ `109,482,240` BERT)
- `H1_Symmetric_Concat`: **401,213** new parameters (`Dropout(0.20) -> Linear(256, 128) -> GELU -> Linear(128, 1)` head; + `109,482,240` BERT)
- `H2_Gated_Hybrid`: **426,687** new parameters (+ `109,482,240` BERT)

### 3.2 Matched Loss Function, Matched Backbone Schedule & Hyperparameters
To ensure **zero loss or schedule confound** between `B2_BERT_Retrained`, `H1_Symmetric_Concat`, `A1`–`A3`, and `H2_Gated_Hybrid`:
- **Unified Primary Classification Loss (ALL Trainable Models):** Class-balanced binary cross-entropy **`BCEWithLogitsLoss(pos_weight=2.0)`** (exact inverse-frequency weighting for `D_train`'s 2:1 ratio, producing well-calibrated log-odds without Focal distortion).
- **Joint `H2_Gated_Hybrid` Objective:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(z_{\text{fused}}, y) + \lambda_{\text{bert}}\,\mathcal{L}_{\text{BCE}}(z_{\text{bert}}, y) + \lambda_{\text{lex}}\,\mathcal{L}_{\text{BCE}}(z_{\text{lex}}, y) + \lambda_{\text{gate}}\,\mathcal{R}_{\text{gate}}(\mathbf{g}_{\text{raw}})$$
  with default $\lambda_{\text{bert}} = 0.20$, $\lambda_{\text{lex}} = 0.30$, $\lambda_{\text{gate}} = 0.05$ (and each term isolated individually in `A1`–`A3`, §4.2).
- **Per-Channel Gate Regularizer** (over non-dropped samples $\mathcal{S}_{\text{both}}$; `0.0` if $|\mathcal{S}_{\text{both}}| = 0$):
  $$\mathcal{R}_{\text{gate}}(\mathbf{g}_{\text{raw}}) = \frac{1}{128} \sum_{j=1}^{128} \left(\bar{g}_{\cdot, j} - 0.5\right)^2, \qquad \bar{g}_{\cdot, j} = \frac{1}{|\mathcal{S}_{\text{both}}|} \sum_{i \in \mathcal{S}_{\text{both}}} g_{\text{raw}, i, j}$$
- **Unified 4-Epoch Differential-LR Schedule (Identical Across `B2`, `H1`, `A1`–`A3`, `H2`):**
  - Batch size: $B_{\text{phys}}=32$, `grad_accum=2` $\implies B_{\text{eff}}=64$, `drop_last=True` $\implies 468$ steps/epoch (`1,872` steps total over 4 epochs).
  - **All 12 BERT layers + embeddings unfrozen from Step 1** with differential learning rates and **10% linear warmup (`187` steps)** followed by cosine decay to $10^{-6}$:
    - BERT embeddings: $\eta_{\text{emb}} = 1.0 \times 10^{-5}$
    - BERT Transformer layers $l \in \{0, \dots, 11\}$: $\eta_l = 2.0 \times 10^{-5} \cdot 0.95^{(11 - l)}$
    - New head / pooling / lexical / fusion modules: $\eta_{\text{head}} = 3.0 \times 10^{-4}$
  - `B1_Lexical_Only`: 15 epochs on `D_train`, $\eta = 1.0 \times 10^{-3}$ cosine to $10^{-5}$, `BCEWithLogitsLoss(pos_weight=2.0)`.
- **Optimizer & Precision:** `AdamW` ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$), weight decay `0.01` on 2D+ weights, `0.0` on biases/`LayerNorm`/`ElementwiseAffine`, grad clip `1.0`. Mixed precision `bf16` (Ampere+) or `fp16` + `GradScaler` (T4/Volta).
- **Early Stopping, Thresholding & Calibration:**
  - Validate every `0.5` epoch (`234` steps) on `D_val`; checkpoint on max `D_val` **PR-AUC** (patience = 4 checks).
  - Select frozen operating threshold $\tau^*$ strictly on `D_val` at **1.0% FPR** (54th highest benign score).
  - For ECE / Brier reporting under 9:1 test prior, use 5-fold OOF Platt Scaling on `D_val` strictly as an in-validation diagnostic, then **fit final Platt parameters $(a, b)$ on 100% of `D_val`** ($z_{\text{cal}} = a z + b$) and apply that single frozen $(a, b)$ to all test slices (zero test-set fitting).

---

## 4. Exact 5-Row Ablation Table, Single-Factor Decomposition & Evaluation Protocol

### 4.1 Mandatory Stage-0 Empirical Difficulty Gate (Run BEFORE GPU Training)
- **`B0b_CharTFIDF_LR`:** Character `(3, 5)`-gram TF-IDF (`max_features=50,000`, `sublinear_tf=True`, fit strictly on `D_train` $x_{\text{norm}}$) + L2 `LogisticRegression(class_weight={0:1, 1:2}, C=1.0)`.
- **Explicit Pre-Registered Decision Rules:**
  1. **Headline Promotion Rule:** If `B0b_CharTFIDF_LR` achieves **$\text{PR-AUC} \ge 0.985$ on BOTH `T_unseen_tamper` AND `T_unseen_domain`** (or $\ge 0.985$ on `T_double_ood`), formally **promote 3-seed `T_lofo` (mean PR-AUC of F2 + F4) and `T_hard_neg` FPR (with non-inferiority gate)** as the two co-primary confirmatory endpoints (replacing `T_double_ood` as Endpoint 1).
  2. **Drop / Simplify Rule:** If `B0b_CharTFIDF_LR` OR `C2_B1_LightGBM` achieves **BOTH** $\text{PR-AUC}_{\text{LOFO}} \ge 0.980$ (mean F2+F4) **AND** `T_hard_neg` Overall FPR $\le 0.020$ at $\tau^*$ (with attack $\text{TPR}(\tau^*) \ge 0.95$ on `T_lofo`), **STOP before running full 3-seed Transformer sweeps** — report the lightweight model as the primary finding and descope `H2_Gated_Hybrid` to a targeted failure-mode study rather than claiming need for a 110M-parameter gated Transformer.

### 4.2 Primary 5-Row Controlled Ablation Matrix (3 Seeds: `42, 1337, 2026`, Identical Loss & Schedule)

| Row | Model ID | Semantic Branch & Input | Lexical Branch ($k=30$) | Fusion & Regularization | Loss & Schedule | Causal Factor Isolated |
|---:|---|---|---|---|---|---|
| **1** | `B0_Nitvob_OffShelf` *(or `B0_Nitvob_Repro`)* | `nitvob/sqli-detector` on $x_{\text{raw}}$ | None | None | Pinned Kaggle pipeline | External single-source baseline floor |
| **2** | `B1_Lexical_Only` | None | Full $k=30$ (OOF Block A + B + C) | Residual MLP `[30->128->128->64->1]` | `BCE(pos_weight=2.0)`, 15 ep | Pure lexical ceiling |
| **3** | `B2_BERT_Retrained` | 12-layer BERT + `MaskedAttentionPool` + `Linear(768, 1)` on $x_{\text{norm}}$ | None | None | `BCE(pos_weight=2.0)`, 4 ep diff-LR | Matched-loss/schedule vanilla BERT |
| **4** | `H1_Symmetric_Concat` | 12-layer BERT + Bottleneck `[768->256->128]` + `LN(128)` on $x_{\text{norm}}$ | Full $k=30 \to$ MLP `[30->128]` + `LN(128)` | Symmetric Concat `[128 \|\| 128] -> Dropout(0.20) -> 128 -> 1` | **Identical to `B2`** | Adding lexical branch via symmetric early fusion |
| **5** | `H2_Gated_Hybrid` (**Proposed**) | Identical to `H1` | Identical to `H1` | Strictly Convex Gate + ModDrop + Pre-Drop Aux + Per-Channel Gate Reg | **Identical to `B2`/`H1`** (+ aux/reg) | Full proposed adaptive gated fusion (decomposed in §4.3) |

### 4.3 Descriptive Single-Factor Component Ladder & Fairness Controls (Seed `42`)
*(Note: Because `A1`–`A3` run on 1 seed [`42`] for GPU economy, their deltas are reported strictly as **descriptive diagnostics**, NOT confirmatory significance tests. If any single step produces a >1.5 pp swing on seed `42`, optionally expand that step to 3 seeds.)*

| Control / Step ID | Exact Delta vs. Previous Row | Cost | Causal / Fairness Question Answered |
|---|---|---|---|
| **`A1_GateOnly`** | `H1` $\to$ replace concat with Strictly Convex Gate (`ModDrop=0, Aux=0, GateReg=0`) | ~14 min | Descriptive isolation of **gating alone** vs. `H1_Symmetric_Concat`. |
| **`A2_Gate_ModDrop`** | `A1` + Modality Dropout (`0.20 / 0.10`, `Aux=0, GateReg=0`) | ~14 min | Descriptive isolation of **modality dropout** alone. |
| **`A3_Gate_ModDrop_Aux`** | `A2` + Pre-Dropout Aux Heads (`0.20 / 0.30`, **`GateReg=0`**) | ~14 min | Descriptive isolation of **aux heads** alone + **unregularized gate reference** for Fig. 2. |
| **`C1_B0_on_x_norm`** | `nitvob/sqli-detector` evaluated on $x_{\text{norm}}$ | ~1 min | Separates raw encoding failure vs. domain/tamper shift in `B0`. |
| **`C2_B1_LightGBM`** | Tuned LightGBM (`max_depth=6, num_leaves=31, scale_pos_weight=2.0`) on $k=30$ | ~10 sec | Strong tabular GBDT baseline validating $k=30$ features. |
| **`C3_LateFusion_Stack`** | Logistic stacking $w_1 z_{\text{B2}} + w_2 z_{\text{B1}} + b$ (5-fold OOF diagnostic on `D_val`, final weights fit on full `D_val`) | ~5 sec | Tests whether end-to-end fusion beats trivial score-level stacking. |
| **`C4_BERT_Raw`** | `B2_BERT_Retrained` trained & evaluated on $x_{\text{raw}}$ | ~14 min | Isolates exact gain of RFC canonicalization ($x_{\text{raw}} \to x_{\text{norm}}$). |

### 4.4 Pre-Registered Statistical Decision Rule, Seed-Averaged-Delta Bootstrap & Diagnostics
1. **Pre-Registered Confirmatory Primary Comparison (Holm-Bonferroni, $\alpha = 0.05$):**
   Pre-register **one** primary model pair — **`H2_Gated_Hybrid` vs. `B2_BERT_Retrained`** — across **two co-primary endpoints**, yielding **one single p-value per endpoint** for exact Holm-Bonferroni correction:
   - **Endpoint 1 (OOD Detection):** **`T_double_ood` PR-AUC** — OR, if triggered by Stage-0 Rule 1 (§4.1), 3-seed **`T_lofo` composite PR-AUC** $=\frac{1}{2}(\text{PR-AUC}_{\text{F2}} + \text{PR-AUC}_{\text{F4}})$.
   - **Endpoint 2 (Hard-Negative FPR with Anti-Conservatism Non-Inferiority Gate):** **`T_hard_neg` Overall FPR @ frozen $\tau^*$** (lower is better), **STRICTLY SUBJECT TO** pre-registered **Non-Inferiority on Attack Recall at the exact same frozen $\tau^*$**:
     - Let $\Delta_{\text{TPR}}(\tau^*) = \text{TPR}_{\text{H2}}(\tau^*) - \text{TPR}_{\text{B2}}(\tau^*)$ on Endpoint 1's OOD test set (`T_double_ood`, or mean of `T_lofo_F2`/`T_lofo_F4`).
     - Endpoint 2 counts as a confirmed win **ONLY IF** (a) Holm-adjusted $p_{\text{FPR}} < 0.05$ with $\bar{\Delta}_{\text{FPR}} < 0$ **AND** (b) the 95% lower confidence bound of $\bar{\Delta}_{\text{TPR}}(\tau^*)$ is $\ge \delta_{\text{NI}} = -0.01$ (`-1.0` percentage point), preventing a conservative model from winning `T_hard_neg` by sacrificing recall.
   All other pairwise comparisons (`H2` vs. `H1`, `H2` vs. `C3`, `A1`–`A3`, per-family slices) are reported transparently as **exploratory / secondary**.
2. **Exact Seed-Averaged-Delta Cluster Block Bootstrap (One Single p-Value per Endpoint; Zero Ensemble Distortion):**
   - Report individual-model `mean ± std` across seeds `42, 1337, 2026`.
   - **Never** average raw logits across seeds (which tests a 3-model ensemble). Instead, run $B_{\text{boot}} = 2{,}000$ paired Cluster-Level Block Bootstrap resamples over `attack_id` clusters (malicious rows) and `query_template_id` clusters (benign rows). In each resample $b$:
     1. Compute the target metric **independently for each seed** $s \in \{42, 1337, 2026\}$ on resample $b$: $M_s^{(b)}(\text{H2})$ and $M_s^{(b)}(\text{B2})$.
     2. Compute the per-seed difference $\Delta_s^{(b)} = M_s^{(b)}(\text{H2}) - M_s^{(b)}(\text{B2})$ (for `T_lofo`, $\Delta_{s,\text{LOFO}}^{(b)} = \frac{1}{2}(\Delta_{s,\text{F2}}^{(b)} + \Delta_{s,\text{F4}}^{(b)})$).
     3. Average the **metric differences** across the 3 seeds: $\bar{\Delta}^{(b)} = \frac{1}{3}\sum_{s} \Delta_s^{(b)}$.
   - Compute **one exact two-sided p-value** and **one 95% percentile CI** per endpoint directly from $\{\bar{\Delta}^{(b)}\}_{b=1}^{2000}$, and feed those 2 exact p-values into Holm-Bonferroni at $\alpha = 0.05$. Also report per-seed point deltas and `k/3` win counts transparently.
3. **Separated Metric Reporting (Matched-FPR vs. Transferred $\tau^*$):**
   - *Threshold-Free / Matched-FPR:* **PR-AUC**, **ROC-AUC**, **Recall @ Test FPR $\le 0.5\%$**, **Recall @ Test FPR $\le 1.0\%$**.
   - *Deployment Transfer (frozen `D_val` $\tau^*$ @ 1.0% FPR):* **TPR @ $\tau^*$**, **Empirical FPR @ $\tau^*$**, **$F_1$ @ $\tau^*$**, **ECE / Brier** (via full-`D_val` Platt Scaling, with 5-fold OOF `D_val` ECE logged as a validation diagnostic).
   - *Hard-Negative Stress (`T_hard_neg` @ $\tau^*$):* **Overall FPR** + **FPR-H1 (XSS)**, **FPR-H2 (Complex Benign URLs)**, **FPR-H3 (SQL-Adjacent English)**.
   - *Per-Tamper & LOFO Breakdown:* Separate empirically flagged RFC-Canonicalized (Trivial) tampers (§1.3) from hard obfuscation families.
4. **High-ROI Viva Figures (Exploratory Diagnostics — Not Confirmation-Biased Pass Gates):**
   - **`Fig. 1` — Per-Tamper-Family & LOFO Recall/F1 Chart:** Grouped bars comparing `B0b_CharTFIDF_LR`, `B2_BERT_Retrained`, `H1_Symmetric_Concat`, and `H2_Gated_Hybrid` across mechanism families and held-out LOFO folds.
   - **`Fig. 2` — Exploratory Fusion Gate Activation Chart (Regularized vs. Unregularized):** Side-by-side distribution of $\bar{g}_i = \frac{1}{128}\sum_j g_{i,j}$ for **`H2_Gated_Hybrid` ($\lambda_{\text{gate}}=0.05$)** AND **`A3_Gate_ModDrop_Aux` ($\lambda_{\text{gate}}=0.0$)** across *Plain SQLi*, *Unseen-Tamper SQLi*, *XSS (H1)*, *Complex Benign URLs (H2)*, and *SQL-Adjacent English (H3)*. Reported honestly regardless of outcome (never a pass/fail gate).

---

## 5. Concrete Empirical-First 6-Step Coding Order & Verification Gates

### Repository File Layout
```text
SQLi Hybrid Fusion/
├── SQLi_Hybrid_Spec.md              # Frozen Implementation Blueprint (v3.1)
├── requirements.txt                 # torch, transformers, pyahocorasick, lightgbm, scikit-learn, pandas, pyarrow, matplotlib, seaborn, pytest
├── src/
│   ├── preprocess.py                # Stage 0–3 RFC canonicalization + Stage 4 budgeted tokenization + norm_hash
│   ├── lexicons.py                  # Static V_SQL (140), V_HTTP (85), V_OVR (16), C1..C5 (175 signatures, weights {1,2,3})
│   ├── lexical_features.py          # Exact k=30 extractor (5-fold OOF Block A + B + C), masked Mean/Std+5tanh scaler
│   ├── dataset.py                   # PyTorch Dataset + dynamic batch-padding collator (L <= 192)
│   ├── models.py                    # B1, B2, H1, A1, A2, A3, H2
│   ├── losses.py                    # Unified BCEWithLogitsLoss(pos_weight=2.0) + per-channel R_gate
│   └── metrics.py                   # Matched-FPR Recall, tau*@1% Val FPR, Platt ECE/Brier, Seed-Averaged-Delta Cluster Bootstrap, NI gate
├── scripts/
│   ├── audit_splits.py              # Step 1: Audit labels/insider/admin templates, purge conflicting norm_hash, build splits + LOFO, pin nitvob
│   ├── run_stage0_probe.py          # Step 2: Fit k=30 OOF features + run Char TF-IDF LR, B1, LightGBM (standard + 4-fold LOFO) -> Go/No-Go Gate
│   ├── train_transformers.py        # Step 3–4: Train B2, H1, H2 (3 seeds) + A1..A3, C4 (seed 42) + 2-fold hard LOFO (1 or 3 seeds)
│   ├── evaluate_all.py              # Step 5: Fit C3_LateFusion_Stack, full-val Platt, seed-averaged-delta bootstraps, Holm + NI gate
│   └── generate_figures.py          # Step 6: Render Fig. 1 (Per-Family/LOFO) & Fig. 2 (H2 vs unregularized A3 Gate Activations)
└── tests/
    ├── test_preprocess_lexical.py   # Adversarial unit tests, OOF leakage test, constant-feature masking test
    └── test_models_shapes.py        # Forward/backward shape, exact param counts, pre-dropout aux, R_gate check
```

### Ordered Execution Plan (Audit & Probe FIRST, Then GPU Training)
1. **Step 1 — Data Audit, Label/Template Hygiene & Split Freeze (`src/preprocess.py`, `scripts/audit_splits.py`, `tests/test_preprocess_lexical.py`):**
   - Inspect `Superviz26-SQL` `insider` rows and cross-label `norm_hash` conflicts; purge all conflicting `norm_hash`es, export 200 short non-metacharacter `label=1` rows to `splits/suspicious_attack_audit.csv` for manual noise audit, exclude all 14 shared administrative templates, empirically flag RFC-Canonicalized (Trivial) tampers in `splits/tamper_audit.json`, and log exact realized distinct template counts per `(domain, split, class)` in `splits/split_manifest.json`.
   - Verify `nitvob/sqli-detector` repo accessibility/weights and pin commit SHA in `splits/versions.json`.
   - Build both standard OOD splits (exact integer template allocations `B: 28/6/9`, `C: 40/9/13`, `D: 20/5/7`, `A: 22/22/7`, cap `400`) and frozen `splits/lofo_manifest.json`.
   - **Gate 1:** `pytest tests/test_preprocess_lexical.py` passes; `audit_splits.py` asserts 0% cross-label `norm_hash` conflicts, 0% admin template presence, 0% template/`attack_id`/`tamper_method` overlap, and disjoint Domain A pools $A^{\text{ben}}_{1,2,3}$.
2. **Step 2 — OOF Lexical Features & Stage-0 Empirical Difficulty Gate (`src/lexicons.py`, `src/lexical_features.py`, `scripts/run_stage0_probe.py`):**
   - Compute 5-fold group-OOF Block A features on `D_train` (full-`D_train` counts on val/test), log-and-mask any constant feature ($\sigma_j < 10^{-6}$), and cache `k=30` feature tensors.
   - Run **Char `(3,5)`-gram TF-IDF + LR (`B0b`)**, **`B1_Lexical_Only`** (3 seeds), **`C2_B1_LightGBM`**, and `B0`/`C1` across all splits **plus 4-fold LOFO** (<10 min total).
   - **Gate 2 (Empirical Go/No-Go Check):** Apply §4.1 Rules 1 & 2 explicitly: either proceed with standard `T_double_ood`, promote 3-seed `T_lofo` + `T_hard_neg` as co-primary endpoints, or STOP/simplify if lightweight models already clear $\text{PR-AUC}_{\text{LOFO}} \ge 0.980$ and `T_hard_neg` FPR $\le 0.020$ with $\text{TPR}(\tau^*) \ge 0.95$.
3. **Step 3 — Model Verification & Descriptive Single-Factor Ladder (`src/models.py`, `src/losses.py`, `tests/test_models_shapes.py`, `scripts/train_transformers.py`):**
   - Implement `B2`, `H1`, `A1`, `A2`, `A3`, `H2` under unified `BCEWithLogitsLoss(pos_weight=2.0)` and unified 4-epoch diff-LR schedule.
   - Run seed-`42` headline + descriptive ladder (`B2`, `H1`, `A1`, `A2`, `A3`, `H2`, `C4` = 7 runs, ~1.6 hrs) to verify exact marginal behavior and inspect unregularized (`A3`) vs. regularized (`H2`) gates.
   - **Gate 3:** `pytest tests/test_models_shapes.py` passes (exact param counts & OOF/aux invariants); peak VRAM $\le 6.5\text{ GB}$.
4. **Step 4 — Multi-Seed Headline Runs & Hard-Family LOFO (`scripts/train_transformers.py`):**
   - Complete remaining seeds (`1337, 2026`) for `B2`, `H1`, `H2` (6 runs, ~1.4 hrs).
   - Run 2-fold hard-family LOFO (`F2: Comments`, `F4: Syntax Rewrite`) from `splits/lofo_manifest.json`: **all 3 seeds** (~4.2 hrs / 18 runs across two checkpointed sessions, or ~2.8 hrs / 12 runs on confirmatory `B2` & `H2` + 1-seed `H1`) if `T_lofo` is promoted to co-primary; otherwise seed `42` (~1.4 hrs / 6 runs) as an exploratory check.
   - **Gate 4:** All checkpoints, raw test/val logits, and `H2`/`A3` per-sample gate activations saved cleanly with zero NaN gradients.
5. **Step 5 — Seed-Averaged-Delta Cluster Bootstrapping & Evaluation Tables (`src/metrics.py`, `scripts/evaluate_all.py`):**
   - Fit `C3_LateFusion_Stack` and Platt calibrators (5-fold OOF `D_val` diagnostic + final fit on 100% of `D_val`); compute matched-FPR metrics, frozen $\tau^*$ @ 1.0% Val FPR metrics, symmetric `norm_hash`-disjoint audit, per-tamper/LOFO breakdowns, **seed-averaged-delta** $B_{\text{boot}}=2{,}000$ cluster block bootstraps (1 exact p-value per endpoint), Holm-Bonferroni correction, and the Endpoint 2 non-inferiority gate ($\delta_{\text{NI}} = -0.01$).
   - **Gate 5:** All reproducible CSV/Markdown tables (`main_ablation.md`, `component_ablation.md`, `lofo_breakdown.md`, `controls_appendix.md`) written cleanly.
6. **Step 6 — Exploratory Diagnostic Figures (`scripts/generate_figures.py`):**
   - Render `results/figures/fig1_per_tamper_family_lofo.png` and `results/figures/fig2_gate_activations_reg_vs_unreg.png` (`H2` vs. unregularized `A3` side-by-side) as honest reported diagnostics.
