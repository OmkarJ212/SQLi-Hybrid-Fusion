"""Exact k=30 lexical feature extractor with 5-fold OOF Block A & safe scaling (Step 2).

Implements ``SQLi_Hybrid_Spec.md`` §2.2–2.3:
- Block A (8 dims, f00..f07): 5-fold ``StratifiedGroupKFold`` out-of-fold
  overlap-penalized SQL / benign-parameter mixture log-odds features (zero
  in-sample target-encoding leakage on ``D_train``).
- Block B (10 dims, f08..f17): delimiter-agnostic Aho-Corasick risk vector
  (``A_sum_c`` and ``A_cov_c`` across ``C1..C5``).
- Block C (12 dims, f18..f29): protocol-general structural, entropy, and
  RFC normalization-delta features.
- Train-only ``MaskedMeanStdTanhScaler`` with ``sigma_floor=0.05``,
  ``constant_eps=1e-6``, ``tanh_bound=5.0``, and safe log-and-mask handling
  for constant features.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from sqli_fusion.data.preprocess import canonicalize_payload
from sqli_fusion.features.lexicons import (
    AC_BACKEND,
    AC_CATEGORIES,
    AC_PATTERNS,
    V_HTTP,
    V_OVR,
    V_SQL,
    build_aho_corasick_automaton,
    scan_ac_patterns,
)
from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM, FEATURE_NAMES
from sqli_fusion.provenance import atomic_write_json, read_json, sha256_file

logger = logging.getLogger(__name__)

# Exact Block A tokenizer regex (`/*!` strictly ordered before `/*`)
BLOCK_A_TOKEN_RE = re.compile(
    r"<=|>=|<>|!=|\|\||&&|--|/\*!|/\*|\*/|://|[a-z_][a-z0-9_]*|\d+(?:\.\d+)?|[^\s\w]"
)

# Block C regexes
_RE_CONTIGUOUS_TOK = re.compile(r"[A-Za-z0-9+/=._-]+")
_RE_NON_ALNUM_WS = re.compile(r"[^A-Za-z0-9\s]")
_RE_ALPHA_LOWER = re.compile(r"[a-z]+")

# Combined Block A vocabulary V = V_SQL | V_HTTP | V_OVR
_V_ALL: frozenset[str] = V_SQL | V_HTTP | V_OVR
_AC_CATEGORY_SIZES: tuple[tuple[str, int], ...] = tuple(
    (cat, len(AC_PATTERNS[cat])) for cat in AC_CATEGORIES
)

_EVAL_KEY_PREFIX: str = "eval__"


def tokenize_block_a(x_norm: str) -> list[str]:
    """Tokenize ``x_norm`` with the deterministic Block A regex."""
    if not x_norm:
        return []
    return BLOCK_A_TOKEN_RE.findall(x_norm)


class BlockALogOdds:
    """Overlap-penalized SQL vs. benign-parameter token log-odds encoder (Block A, 8 dims)."""

    def __init__(
        self,
        *,
        beta: float = 1.0,
        eps: float = 1.0e-8,
        beta_shrinkage_num: float = 0.50,
        beta_shrinkage_den: float = 1.00,
        window_size: int = 8,
        ovr_sql_weight_thresh: float = 1.0,
    ) -> None:
        self.beta = float(beta)
        self.eps = float(eps)
        self.beta_shrinkage_num = float(beta_shrinkage_num)
        self.beta_shrinkage_den = float(beta_shrinkage_den)
        self.window_size = int(window_size)
        self.ovr_sql_weight_thresh = float(ovr_sql_weight_thresh)

        self.c_mal_: dict[str, int] = {}
        self.c_ben_: dict[str, int] = {}
        self.total_mal_: int = 0
        self.total_ben_: int = 0
        self.w_sql_: dict[str, float] = {}
        self.w_ben_: dict[str, float] = {}
        self._fitted: bool = False

    def fit(self, tokens_list: Sequence[list[str]], labels: np.ndarray) -> BlockALogOdds:
        """Estimate token weights strictly on the supplied training split."""
        labels_arr = np.asarray(labels, dtype=np.int64)
        if len(tokens_list) != labels_arr.shape[0]:
            raise ValueError(
                f"Length mismatch between tokens_list ({len(tokens_list)}) "
                f"and labels ({labels_arr.shape[0]})"
            )

        c_mal: Counter[str] = Counter()
        c_ben: Counter[str] = Counter()
        v_all = _V_ALL

        for toks, y in zip(tokens_list, labels_arr):
            target = c_mal if int(y) == 1 else c_ben
            for tok in toks:
                if tok in v_all:
                    target[tok] += 1

        vocab_size = len(v_all)
        total_mal = int(sum(c_mal.values()))
        total_ben = int(sum(c_ben.values()))
        denom_mal = float(total_mal) + self.beta * float(vocab_size)
        denom_ben = float(total_ben) + self.beta * float(vocab_size)

        w_sql: dict[str, float] = {}
        w_ben: dict[str, float] = {}
        eps = self.eps
        beta = self.beta

        for tok in v_all:
            p_sql = (float(c_mal.get(tok, 0)) + beta) / denom_mal
            p_ben = (float(c_ben.get(tok, 0)) + beta) / denom_ben
            gamma = abs(p_sql - p_ben) / (p_sql + p_ben + eps)
            log_ratio = math.log(p_sql / p_ben)
            w_sql[tok] = gamma * max(0.0, log_ratio)
            w_ben[tok] = gamma * max(0.0, -log_ratio)

        self.c_mal_ = dict(c_mal)
        self.c_ben_ = dict(c_ben)
        self.total_mal_ = total_mal
        self.total_ben_ = total_ben
        self.w_sql_ = w_sql
        self.w_ben_ = w_ben
        self._fitted = True
        return self

    def transform_one(self, tokens: list[str]) -> list[float]:
        """Transform a single tokenized ``x_norm`` into exact Block A dims ``[f00..f07]``."""
        if not self._fitted:
            raise RuntimeError("BlockALogOdds must be fitted before calling transform_one().")

        m = len(tokens)
        eps = self.eps
        w_sql_get = self.w_sql_.get
        w_ben_get = self.w_ben_.get

        if m == 0:
            s_sql = 0.0
            s_ben = 0.0
            f00 = 0.0
            f01 = 0.0
            r_mix = self.beta_shrinkage_num / self.beta_shrinkage_den
            f03 = 0.0
            f04 = 0.0
            f05 = 0.0
            f06 = 0.0
            p = min(max(r_mix, 1.0e-12), 1.0 - 1.0e-12)
            f07 = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
            return [f00, f01, r_mix, f03, f04, f05, f06, f07]

        ws = [w_sql_get(tok, 0.0) for tok in tokens]
        wb = [w_ben_get(tok, 0.0) for tok in tokens]

        sum_ws = sum(ws)
        sum_wb = sum(wb)
        denom_m = float(m) + eps

        s_sql = sum_ws / denom_m
        s_ben = sum_wb / denom_m

        f00 = math.log1p(s_sql)
        f01 = math.log1p(s_ben)
        r_mix = (s_sql + self.beta_shrinkage_num) / (s_sql + s_ben + self.beta_shrinkage_den)

        m_llr = sum_ws - sum_wb
        f03 = math.copysign(math.log1p(abs(m_llr)), m_llr) if m_llr != 0.0 else 0.0

        # Sliding window max over window length min(8, m)
        win = min(self.window_size, m)
        cur_sum = sum(ws[:win])
        best_sum = cur_sum
        for idx in range(win, m):
            cur_sum += ws[idx] - ws[idx - win]
            if cur_sum > best_sum:
                best_sum = cur_sum
        peak_win = best_sum / float(win)
        f04 = math.log1p(max(0.0, peak_win))

        # Overlap ratio & SQL-contextualized overlap ratio
        v_ovr = V_OVR
        thresh = self.ovr_sql_weight_thresh
        ovr_count = 0
        ovr_near_sql = 0
        for idx, tok in enumerate(tokens):
            if tok in v_ovr:
                ovr_count += 1
                lo = max(0, idx - 2)
                hi = min(m, idx + 3)
                for nbr in range(lo, hi):
                    if nbr != idx and ws[nbr] > thresh:
                        ovr_near_sql += 1
                        break

        f05 = float(ovr_count) / denom_m
        f06 = float(ovr_near_sql) / float(max(1, ovr_count))

        p = min(max(r_mix, 1.0e-12), 1.0 - 1.0e-12)
        f07 = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

        return [f00, f01, r_mix, f03, f04, f05, f06, f07]

    def transform_many(self, tokens_list: Sequence[list[str]]) -> np.ndarray:
        """Transform a sequence of token lists into an ``(N, 8)`` ``float64`` array."""
        n = len(tokens_list)
        out = np.empty((n, 8), dtype=np.float64)
        for i, toks in enumerate(tokens_list):
            out[i] = self.transform_one(toks)
        return out

    def summary(self, top_k: int = 15) -> dict[str, Any]:
        """Return compact JSON-serializable diagnostics for full-train Block A weights."""
        if not self._fitted:
            raise RuntimeError("BlockALogOdds must be fitted before calling summary().")

        top_sql = sorted(self.w_sql_.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        top_ben = sorted(self.w_ben_.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return {
            "vocab_size": len(_V_ALL),
            "total_mal_vocab_tokens": int(self.total_mal_),
            "total_ben_vocab_tokens": int(self.total_ben_),
            "observed_mal_vocab_types": int(len(self.c_mal_)),
            "observed_ben_vocab_types": int(len(self.c_ben_)),
            "top_sql_tokens": [
                {
                    "token": tok,
                    "w_sql": round(float(w), 6),
                    "c_mal": int(self.c_mal_.get(tok, 0)),
                    "c_ben": int(self.c_ben_.get(tok, 0)),
                }
                for tok, w in top_sql
            ],
            "top_ben_tokens": [
                {
                    "token": tok,
                    "w_ben": round(float(w), 6),
                    "c_mal": int(self.c_mal_.get(tok, 0)),
                    "c_ben": int(self.c_ben_.get(tok, 0)),
                }
                for tok, w in top_ben
            ],
        }


def extract_block_b_and_c(
    x_raw_list: Sequence[str],
    x_norm_list: Sequence[str],
    automaton: Any,
    *,
    max_lex_bytes: int = 4096,
) -> np.ndarray:
    """Extract Block B (f08..f17) and Block C (f18..f29) into an ``(N, 22)`` ``float32`` array.

    Column order matches ``FEATURE_NAMES[8:30]`` verbatim.
    """
    if len(x_raw_list) != len(x_norm_list):
        raise ValueError(
            f"Length mismatch between x_raw_list ({len(x_raw_list)}) "
            f"and x_norm_list ({len(x_norm_list)})"
        )

    n = len(x_raw_list)
    out = np.empty((n, 22), dtype=np.float32)

    findall_tok = _RE_CONTIGUOUS_TOK.findall
    findall_sym = _RE_NON_ALNUM_WS.findall
    findall_alpha = _RE_ALPHA_LOWER.findall
    cat_sizes = _AC_CATEGORY_SIZES

    for i in range(n):
        raw_val = x_raw_list[i]
        norm_val = x_norm_list[i]
        x_raw = "" if raw_val is None else str(raw_val)
        rec = canonicalize_payload(x_raw, max_lex_bytes=max_lex_bytes)
        x_norm = rec.x_norm if norm_val is None else str(norm_val)

        # Block B: f08..f12 (A_sum_c), f13..f17 (A_cov_c)
        hits = scan_ac_patterns(x_norm, automaton)
        for c_idx, (cat, cat_size) in enumerate(cat_sizes):
            cat_hits = hits[cat]
            if cat_hits:
                weight_sum = sum(w for _, w in cat_hits)
                unique_count = len({p for p, _ in cat_hits})
                out[i, c_idx] = math.log1p(weight_sum)
                out[i, 5 + c_idx] = float(unique_count) / float(cat_size)
            else:
                out[i, c_idx] = 0.0
                out[i, 5 + c_idx] = 0.0

        # Block C: f18..f29 (indices 10..21 of out)
        s0 = rec.x_raw
        l0 = rec.raw_len
        denom_l0 = float(max(1, l0))

        # f18: ln(1 + L0)
        out[i, 10] = math.log1p(float(l0))
        # f19: |L0 - |x_norm|| / max(1, L0)
        out[i, 11] = abs(float(l0) - float(len(x_norm))) / denom_l0
        # f20: decode_depth / 2.0
        out[i, 12] = float(rec.decode_depth) / 2.0
        # f21: raw Shannon byte entropy of s0
        out[i, 13] = float(rec.raw_entropy)
        # f22: alphabetic case-alternation rate on s0
        out[i, 14] = float(rec.case_alt_rate)
        # f23: 3 * c_pct_valid / max(1, L0)
        out[i, 15] = (3.0 * float(rec.pct_valid_count)) / denom_l0
        # f24: (c_pct_bad + c_inv) / max(1, L0)
        out[i, 16] = float(rec.pct_bad_count + rec.inv_stripped_count) / denom_l0
        # f25: c_ws_obf / max(1, c_ws_total)
        out[i, 17] = float(rec.ws_obf_count) / float(max(1, rec.ws_total_count))

        # f26: longest contiguous token fraction on s0; 0.0 if no match
        contig_toks = findall_tok(s0)
        max_tok_len = max((len(t) for t in contig_toks), default=0)
        out[i, 18] = float(max_tok_len) / denom_l0

        # f27: quote parity + parenthesis imbalance on x_norm
        c_sq = x_norm.count("'")
        c_dq = x_norm.count('"')
        c_lp = x_norm.count("(")
        c_rp = x_norm.count(")")
        out[i, 19] = (
            float(c_sq % 2)
            + float(c_dq % 2)
            + float(abs(c_lp - c_rp)) / float(max(1, c_lp + c_rp))
        )

        # f28: raw non-alphanumeric symbol density on s0
        sym_count = len(findall_sym(s0))
        out[i, 20] = float(sym_count) / denom_l0

        # f29: short alphabetic fragment ratio on x_norm
        alpha_toks = findall_alpha(x_norm)
        if alpha_toks:
            short_count = sum(1 for tok in alpha_toks if len(tok) <= 2)
            out[i, 21] = float(short_count) / float(len(alpha_toks))
        else:
            out[i, 21] = 0.0

    if not np.isfinite(out).all():
        raise ValueError("Non-finite values produced during Block B/C feature extraction.")
    return out


class MaskedMeanStdTanhScaler:
    """Train-only Mean/Std scaler with sigma_floor=0.05, constant masking, and 5*tanh(z/5)."""

    def __init__(
        self,
        *,
        sigma_floor: float = 0.05,
        constant_eps: float = 1.0e-6,
        tanh_bound: float = 5.0,
    ) -> None:
        self.sigma_floor = float(sigma_floor)
        self.constant_eps = float(constant_eps)
        self.tanh_bound = float(tanh_bound)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.mask_: np.ndarray | None = None
        self.masked_features_: list[dict[str, Any]] = []

    def fit(self, X: Any) -> MaskedMeanStdTanhScaler:
        """Fit mean, std (ddof=0 in float64), and constant-feature mask strictly on D_train."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D array for fit(), got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Input to MaskedMeanStdTanhScaler.fit() contains NaN or Inf.")

        mean = np.mean(arr, axis=0, dtype=np.float64)
        std = np.std(arr, axis=0, ddof=0, dtype=np.float64)
        mask = (std >= self.constant_eps).astype(np.float64)

        n_features = arr.shape[1]
        masked_features: list[dict[str, Any]] = []
        for idx in range(n_features):
            if mask[idx] == 0.0:
                fname = FEATURE_NAMES[idx] if n_features == EXPECTED_FEATURE_DIM else f"f{idx:02d}"
                masked_features.append(
                    {
                        "index": int(idx),
                        "name": fname,
                        "mean": float(mean[idx]),
                        "std": float(std[idx]),
                    }
                )

        if masked_features:
            desc = ", ".join(
                f"f{item['index']:02d} ({item['name']}, std={item['std']:.3e})"
                for item in masked_features
            )
            logger.warning(
                "MaskedMeanStdTanhScaler: masking %d constant/near-constant feature(s) "
                "with std < %.1e: %s",
                len(masked_features),
                self.constant_eps,
                desc,
            )

        self.mean_ = mean
        self.std_ = std
        self.mask_ = mask
        self.masked_features_ = masked_features
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Apply ``mask * tanh_bound * tanh((X - mean) / (tanh_bound * max(std, sigma_floor)))``."""
        if self.mean_ is None or self.std_ is None or self.mask_ is None:
            raise RuntimeError("MaskedMeanStdTanhScaler must be fitted before transform().")

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected 2D array with {self.mean_.shape[0]} features, got shape {arr.shape}"
            )
        if arr.shape[0] == 0:
            return np.empty((0, self.mean_.shape[0]), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Input to MaskedMeanStdTanhScaler.transform() contains NaN or Inf.")

        denom = self.tanh_bound * np.maximum(self.std_, self.sigma_floor)
        scaled = self.mask_ * self.tanh_bound * np.tanh((arr - self.mean_) / denom)
        out = scaled.astype(np.float32)
        assert np.isfinite(out).all(), "Scaled lexical features contain NaN or Inf."
        return out

    def fit_transform(self, X: Any) -> np.ndarray:
        """Fit on ``X`` and immediately transform ``X``."""
        return self.fit(X).transform(X)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted scaler parameters to a JSON-safe dictionary."""
        if self.mean_ is None or self.std_ is None or self.mask_ is None:
            raise RuntimeError("MaskedMeanStdTanhScaler must be fitted before to_dict().")
        return {
            "sigma_floor": float(self.sigma_floor),
            "constant_eps": float(self.constant_eps),
            "tanh_bound": float(self.tanh_bound),
            "mean": [float(v) for v in self.mean_.tolist()],
            "std": [float(v) for v in self.std_.tolist()],
            "mask": [float(v) for v in self.mask_.tolist()],
            "masked_features": list(self.masked_features_),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaskedMeanStdTanhScaler:
        """Reconstruct a fitted ``MaskedMeanStdTanhScaler`` from serialized JSON dict."""
        scaler = cls(
            sigma_floor=float(data["sigma_floor"]),
            constant_eps=float(data["constant_eps"]),
            tanh_bound=float(data["tanh_bound"]),
        )
        scaler.mean_ = np.asarray(data["mean"], dtype=np.float64)
        scaler.std_ = np.asarray(data["std"], dtype=np.float64)
        scaler.mask_ = np.asarray(data["mask"], dtype=np.float64)
        scaler.masked_features_ = list(data.get("masked_features", []))
        return scaler


def _extract_raw_and_norm_lists(
    df: Any,
    *,
    max_lex_bytes: int = 4096,
) -> tuple[list[str], list[str]]:
    """Extract aligned ``(x_raw_list, x_norm_list)`` from a DataFrame."""
    if "x_raw" not in df.columns:
        raise KeyError("DataFrame must contain an 'x_raw' column.")

    x_raw_list = ["" if v is None else str(v) for v in df["x_raw"].fillna("").tolist()]
    if "x_norm" in df.columns:
        x_norm_list = ["" if v is None else str(v) for v in df["x_norm"].fillna("").tolist()]
    else:
        x_norm_list = [
            canonicalize_payload(raw, max_lex_bytes=max_lex_bytes).x_norm for raw in x_raw_list
        ]
    return x_raw_list, x_norm_list


def _compute_train_raw_summary(X_raw: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute per-feature raw distribution summary on D_train (post-OOF, pre-scaling)."""
    summary: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(FEATURE_NAMES):
        col = X_raw[:, idx]
        summary[name] = {
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean": float(np.mean(col)),
            "std": float(np.std(col, ddof=0)),
            "zero_frac": float(np.mean(col == 0.0)),
        }
    return summary


def extract_oof_lexical_features(
    train_df: Any,
    eval_dfs: dict[str, Any],
    *,
    n_folds: int = 5,
    seed: int = 42,
    max_lex_bytes: int = 4096,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Compute 5-fold StratifiedGroupKFold OOF Block A on D_train + Blocks B/C + scaling.

    Returns ``(X_train_scaled, eval_X_scaled_dict, scaler_stats_dict)`` where every
    returned matrix has shape ``(N, 30)``, dtype ``float32``, and strictly finite values.
    """
    n_train = len(train_df)
    if n_train == 0:
        raise ValueError("train_df must be non-empty.")

    for required_col in ("x_raw", "label", "query_template_id", "attack_id"):
        if required_col not in train_df.columns:
            raise KeyError(f"train_df is missing required column: {required_col!r}")

    labels = train_df["label"].astype(np.int64).to_numpy()
    groups_series = (
        train_df["query_template_id"].fillna("").astype(str)
        + "|"
        + train_df["attack_id"].fillna("").astype(str)
    )
    groups = groups_series.to_numpy()

    train_x_raw, train_x_norm = _extract_raw_and_norm_lists(
        train_df, max_lex_bytes=max_lex_bytes
    )
    train_tokens = [tokenize_block_a(s) for s in train_x_norm]

    # Out-of-fold Block A on D_train grouped by (query_template_id | attack_id)
    n_unique_groups = int(len(set(groups.tolist())))
    effective_folds = min(int(n_folds), n_unique_groups)
    if effective_folds < int(n_folds):
        logger.warning(
            "Requested n_folds=%d exceeds unique (query_template_id|attack_id) groups=%d; "
            "falling back to effective_folds=%d.",
            n_folds,
            n_unique_groups,
            effective_folds,
        )

    block_a_train = np.empty((n_train, 8), dtype=np.float64)
    if effective_folds >= 2:
        splitter = StratifiedGroupKFold(
            n_splits=effective_folds, shuffle=True, random_state=int(seed)
        )
        fold_splits = list(splitter.split(np.zeros(n_train, dtype=np.int8), labels, groups))
    else:
        # Degenerate tiny synthetic dataset with <= 1 unique group
        effective_folds = min(int(n_folds), n_train)
        logger.warning(
            "Only %d unique group(s) found in train_df; falling back to StratifiedKFold "
            "with n_splits=%d.",
            n_unique_groups,
            effective_folds,
        )
        if effective_folds >= 2 and len(np.unique(labels)) >= 2:
            splitter_skf = StratifiedKFold(
                n_splits=effective_folds, shuffle=True, random_state=int(seed)
            )
            fold_splits = list(
                splitter_skf.split(np.zeros(n_train, dtype=np.int8), labels)
            )
        else:
            # Extreme fallback: leave-one-out or empty-complement counts
            fold_splits = [
                (
                    np.delete(np.arange(n_train), idx),
                    np.array([idx], dtype=np.int64),
                )
                for idx in range(n_train)
            ]

    assigned = np.zeros(n_train, dtype=bool)
    for tr_idx, val_idx in fold_splits:
        if len(val_idx) == 0:
            continue
        fold_encoder = BlockALogOdds()
        fold_encoder.fit([train_tokens[i] for i in tr_idx], labels[tr_idx])
        block_a_train[val_idx] = fold_encoder.transform_many([train_tokens[i] for i in val_idx])
        assigned[val_idx] = True

    assert bool(assigned.all()), "OOF Block A did not cover every row of train_df."

    # Full-D_train Block A encoder for validation and all test slices
    full_block_a = BlockALogOdds().fit(train_tokens, labels)

    # Single shared Aho-Corasick automaton for Block B + Block C across all splits
    automaton = build_aho_corasick_automaton()
    block_bc_train = extract_block_b_and_c(
        train_x_raw, train_x_norm, automaton, max_lex_bytes=max_lex_bytes
    )

    X_train_raw = np.concatenate(
        [block_a_train, block_bc_train.astype(np.float64)], axis=1
    )
    assert X_train_raw.shape == (n_train, EXPECTED_FEATURE_DIM)
    assert np.isfinite(X_train_raw).all(), "Raw D_train lexical features contain NaN or Inf."

    # Fit train-only MaskedMeanStdTanhScaler strictly on post-OOF D_train
    scaler = MaskedMeanStdTanhScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    assert X_train_scaled.shape == (n_train, EXPECTED_FEATURE_DIM)
    assert X_train_scaled.dtype == np.float32
    assert np.isfinite(X_train_scaled).all()

    # Transform every evaluation split using full-D_train Block A + train-only scaler
    eval_X_scaled: dict[str, np.ndarray] = {}
    for split_name, split_df in eval_dfs.items():
        n_split = len(split_df)
        if n_split == 0:
            eval_X_scaled[split_name] = np.empty((0, EXPECTED_FEATURE_DIM), dtype=np.float32)
            continue

        s_raw, s_norm = _extract_raw_and_norm_lists(split_df, max_lex_bytes=max_lex_bytes)
        s_tokens = [tokenize_block_a(s) for s in s_norm]
        block_a_eval = full_block_a.transform_many(s_tokens)
        block_bc_eval = extract_block_b_and_c(
            s_raw, s_norm, automaton, max_lex_bytes=max_lex_bytes
        )
        X_eval_raw = np.concatenate(
            [block_a_eval, block_bc_eval.astype(np.float64)], axis=1
        )
        X_eval_scaled = scaler.transform(X_eval_raw)
        assert X_eval_scaled.shape == (n_split, EXPECTED_FEATURE_DIM)
        assert X_eval_scaled.dtype == np.float32
        assert np.isfinite(X_eval_scaled).all()
        eval_X_scaled[split_name] = X_eval_scaled

    scaler_dict = scaler.to_dict()
    scaler_stats: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": EXPECTED_FEATURE_DIM,
        "mean": scaler_dict["mean"],
        "std": scaler_dict["std"],
        "mask": scaler_dict["mask"],
        "masked_features": scaler_dict["masked_features"],
        "sigma_floor": scaler_dict["sigma_floor"],
        "constant_eps": scaler_dict["constant_eps"],
        "tanh_bound": scaler_dict["tanh_bound"],
        "ac_backend": AC_BACKEND,
        "oof_folds": int(effective_folds),
        "oof_requested_folds": int(n_folds),
        "oof_seed": int(seed),
        "oof_unique_groups": int(n_unique_groups),
        "v_sql_size": len(V_SQL),
        "v_http_size": len(V_HTTP),
        "v_ovr_size": len(V_OVR),
        "ac_pattern_count": sum(len(AC_PATTERNS[c]) for c in AC_CATEGORIES),
        "block_a_full_counts": full_block_a.summary(),
        "train_raw_summary": _compute_train_raw_summary(X_train_raw),
    }

    return X_train_scaled, eval_X_scaled, scaler_stats


def save_lexical_cache(
    cache_dir: Path,
    X_train: np.ndarray,
    eval_X: dict[str, np.ndarray],
    scaler_stats: dict[str, Any],
) -> dict[str, Any]:
    """Atomically persist scaled lexical matrices (.npz) and scaler_stats.json."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_arr = np.asarray(X_train, dtype=np.float32)
    if train_arr.ndim != 2 or train_arr.shape[1] != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected X_train shape (N, {EXPECTED_FEATURE_DIM}), got {train_arr.shape}"
        )
    if not np.isfinite(train_arr).all():
        raise ValueError("X_train contains NaN or Inf.")

    arrays_to_save: dict[str, np.ndarray] = {"X_train": train_arr}
    shapes: dict[str, list[int]] = {"X_train": list(train_arr.shape)}

    for split_name in sorted(eval_X.keys()):
        arr = np.asarray(eval_X[split_name], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != EXPECTED_FEATURE_DIM:
            raise ValueError(
                f"Expected eval_X[{split_name!r}] shape (N, {EXPECTED_FEATURE_DIM}), "
                f"got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"eval_X[{split_name!r}] contains NaN or Inf.")
        arrays_to_save[f"{_EVAL_KEY_PREFIX}{split_name}"] = arr
        shapes[split_name] = list(arr.shape)

    npz_path = out_dir / "lexical_features.npz"
    tmp_npz_path = out_dir / "lexical_features.npz.tmp"
    with tmp_npz_path.open("wb") as fh:
        np.savez_compressed(fh, **arrays_to_save)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_npz_path, npz_path)

    stats_path = out_dir / "scaler_stats.json"
    atomic_write_json(stats_path, scaler_stats)

    manifest: dict[str, Any] = {
        "feature_dim": EXPECTED_FEATURE_DIM,
        "eval_splits": sorted(eval_X.keys()),
        "shapes": shapes,
        "ac_backend": scaler_stats.get("ac_backend", AC_BACKEND),
        "oof_folds": scaler_stats.get("oof_folds"),
        "files": {
            "lexical_features.npz": {
                "path": str(npz_path),
                "sha256": sha256_file(npz_path),
                "bytes": int(npz_path.stat().st_size),
            },
            "scaler_stats.json": {
                "path": str(stats_path),
                "sha256": sha256_file(stats_path),
                "bytes": int(stats_path.stat().st_size),
            },
        },
    }
    atomic_write_json(out_dir / "lexical_manifest.json", manifest)
    return manifest


def load_lexical_cache(
    cache_dir: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Load persisted scaled lexical matrices and ``scaler_stats.json`` from ``cache_dir``."""
    in_dir = Path(cache_dir)
    npz_path = in_dir / "lexical_features.npz"
    stats_path = in_dir / "scaler_stats.json"

    scaler_stats = read_json(stats_path)
    with np.load(npz_path, allow_pickle=False) as data:
        if "X_train" not in data.files:
            raise KeyError(f"'X_train' missing from {npz_path}")
        X_train = np.asarray(data["X_train"], dtype=np.float32)
        eval_X: dict[str, np.ndarray] = {}
        for key in data.files:
            if key.startswith(_EVAL_KEY_PREFIX):
                split_name = key[len(_EVAL_KEY_PREFIX) :]
                eval_X[split_name] = np.asarray(data[key], dtype=np.float32)

    assert X_train.ndim == 2 and X_train.shape[1] == EXPECTED_FEATURE_DIM
    assert np.isfinite(X_train).all()
    for split_name, arr in eval_X.items():
        assert arr.ndim == 2 and arr.shape[1] == EXPECTED_FEATURE_DIM, (
            f"Unexpected shape for {split_name!r}: {arr.shape}"
        )
        assert np.isfinite(arr).all(), f"Non-finite values in cached split {split_name!r}"

    return X_train, eval_X, scaler_stats


__all__ = [
    "BLOCK_A_TOKEN_RE",
    "BlockALogOdds",
    "MaskedMeanStdTanhScaler",
    "extract_block_b_and_c",
    "extract_oof_lexical_features",
    "load_lexical_cache",
    "save_lexical_cache",
    "tokenize_block_a",
]
