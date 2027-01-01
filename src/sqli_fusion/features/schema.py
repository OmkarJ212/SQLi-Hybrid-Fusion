"""Immutable k=30 lexical feature schema matching SQLi_Hybrid_Spec.md v3.1 §2.2."""

from __future__ import annotations

import math

FEATURE_NAMES: tuple[str, ...] = (
    # Block A: Out-of-fold overlap-penalized SQL / benign-parameter mixture (8 dims)
    "f00_log_s_sql",
    "f01_log_s_ben",
    "f02_r_mix_beta",
    "f03_signed_log_llr",
    "f04_peak_win8_sql",
    "f05_ovr_ratio",
    "f06_ovr_given_sql",
    "f07_h_mix",
    # Block B: Delimiter-agnostic Aho-Corasick risk vector (10 dims: C1..C5 sum + cov)
    "f08_ac_sum_c1",
    "f09_ac_sum_c2",
    "f10_ac_sum_c3",
    "f11_ac_sum_c4",
    "f12_ac_sum_c5",
    "f13_ac_cov_c1",
    "f14_ac_cov_c2",
    "f15_ac_cov_c3",
    "f16_ac_cov_c4",
    "f17_ac_cov_c5",
    # Block C: Protocol-general structural, entropy & normalization-delta (12 dims)
    "f18_log_raw_len",
    "f19_norm_compression_ratio",
    "f20_decode_depth_norm",
    "f21_raw_entropy",
    "f22_case_alternation_rate",
    "f23_pct_valid_ratio",
    "f24_pct_bad_plus_inv_ratio",
    "f25_ws_obf_ratio",
    "f26_max_tok_ratio",
    "f27_quote_paren_imbalance",
    "f28_symbol_density",
    "f29_short_alpha_ratio",
)

EXPECTED_FEATURE_DIM: int = 30
BLOCK_A_SLICE: slice = slice(0, 8)
BLOCK_B_SLICE: slice = slice(8, 18)
BLOCK_C_SLICE: slice = slice(18, 30)

assert len(FEATURE_NAMES) == EXPECTED_FEATURE_DIM
assert len(set(FEATURE_NAMES)) == EXPECTED_FEATURE_DIM


def feature_dict_to_vector(values: dict[str, float]) -> list[float]:
    """Convert a named feature dictionary into an ordered length-30 float vector.

    Rejects missing keys, extra keys, booleans, and non-finite values.
    """
    expected_keys = set(FEATURE_NAMES)
    provided_keys = set(values.keys())
    if provided_keys != expected_keys:
        missing = sorted(expected_keys - provided_keys)
        extra = sorted(provided_keys - expected_keys)
        raise ValueError(f"Feature key mismatch: missing={missing}, extra={extra}")

    vector: list[float] = []
    for name in FEATURE_NAMES:
        raw = values[name]
        if isinstance(raw, bool):
            raise ValueError(f"Feature {name!r} must be numeric, got bool")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Feature {name!r} is non-finite: {value!r}")
        vector.append(value)
    return vector


__all__ = [
    "BLOCK_A_SLICE",
    "BLOCK_B_SLICE",
    "BLOCK_C_SLICE",
    "EXPECTED_FEATURE_DIM",
    "FEATURE_NAMES",
    "feature_dict_to_vector",
]
