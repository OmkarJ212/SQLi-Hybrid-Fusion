"""Adversarial unit tests for Step 1–2 (RFC canonicalization, tokenization & k=30 features)."""

from __future__ import annotations

import hashlib
import math
import struct

import pandas as pd
import pytest

from sqli_fusion.data.preprocess import (
    CANONICAL_COLUMNS,
    CanonicalRecord,
    canonicalize_norm_and_hash,
    canonicalize_payload,
    canonicalize_series,
    extract_user_inputs,
    extract_user_inputs_str,
    tokenize_budgeted,
)


class _WhitespaceMockTokenizer:
    """Lightweight deterministic mock tokenizer mirroring HF encode(text, add_special_tokens)."""

    cls_token_id = 101
    sep_token_id = 102

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for piece in text.split():
            if piece not in self._vocab:
                self._vocab[piece] = 1000 + len(self._vocab)
            ids.append(self._vocab[piece])
        if add_special_tokens:
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids


class _MinimalMockTokenizer:
    """Mock tokenizer without cls_token_id/sep_token_id or add_special_tokens kwarg."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]


def _float_bits(val: float) -> bytes:
    return struct.pack("!d", val)


def test_extract_user_inputs_missing_and_scalars() -> None:
    """Verify None, NaN, pandas NA, plain strings, and non-JSON strings."""
    assert extract_user_inputs(None) == ("", ())
    assert extract_user_inputs(float("nan")) == ("", ())
    assert extract_user_inputs(pd.NA) == ("", ())
    assert extract_user_inputs(pd.NaT) == ("", ())
    assert extract_user_inputs_str(None) == ""

    assert extract_user_inputs(12345) == ("12345", ("12345",))
    assert extract_user_inputs("1' OR '1'='1") == ("1' OR '1'='1", ("1' OR '1'='1",))
    # Invalid JSON starting with '{' (e.g., ODBC escape SQLi) stays intact as a single param
    odbc = "{fn concat('a','b')}"
    assert extract_user_inputs(odbc) == (odbc, (odbc,))


def test_extract_user_inputs_json_key_sorted_and_quote_preserving() -> None:
    """Verify deterministic key-sorted JSON extraction preserving payload-internal quotes."""
    raw_json = (
        '{"z_key": "1\' OR \\"1\\"=\\"1\\"--", '
        '"a_key": "normal_user", '
        '"m_key": [10, null, true, {"b": "tail", "a": "head"}], '
        '"null_key": null}'
    )
    x_raw, params = extract_user_inputs(raw_json)
    assert params == (
        "normal_user",
        "10",
        "true",
        "head",
        "tail",
        "1' OR \"1\"=\"1\"--",
    )
    assert x_raw == "normal_user 10 true head tail 1' OR \"1\"=\"1\"--"
    assert extract_user_inputs_str(raw_json) == x_raw

    # Empty JSON containers produce empty extraction
    assert extract_user_inputs("{}") == ("", ())
    assert extract_user_inputs("[null]") == ("", ())


def test_nfkc_runs_before_percent_decoding() -> None:
    """Verify fullwidth %27 and zero-width %\\u200b27 decode cleanly (RA-PP1)."""
    # Fullwidth percent sign U+FF05 followed by '27'
    fullwidth = "\uff0527"
    rec_fw = canonicalize_payload(fullwidth)
    assert rec_fw.pct_valid_count == 0  # Stage 0 strictly pre-NFKC
    assert rec_fw.pct_bad_count == 0
    assert rec_fw.inv_stripped_count == 0
    assert rec_fw.decode_depth == 1
    assert rec_fw.x_norm == "'"
    assert rec_fw.norm_hash == hashlib.sha256(b"'").hexdigest()

    # Zero-width space U+200B split inside '%27'
    zwsp = "%\u200b27"
    rec_zw = canonicalize_payload(zwsp)
    assert rec_zw.pct_valid_count == 0
    assert rec_zw.pct_bad_count == 1  # '%' not followed by [0-9A-Fa-f]{2} on s0
    assert rec_zw.inv_stripped_count == 1
    assert rec_zw.decode_depth == 1
    assert rec_zw.x_norm == "'"


def test_html_entity_requires_semicolon() -> None:
    """Verify ?a=1&not=2&para=3&reg=us&copy=1 stays uncorrupted (RA-PP4)."""
    qs = "?a=1&not=2&para=3&reg=us&copy=1"
    rec = canonicalize_payload(qs)
    assert rec.x_norm == qs
    assert rec.decode_depth == 0

    # Semicolon-terminated entities DO decode cleanly (up to R_max = 2)
    rec_single = canonicalize_payload("1&#39; OR &#x27;a&#x27;=&apos;a&apos;")
    assert rec_single.x_norm == "1' or 'a'='a'"
    assert rec_single.decode_depth == 1

    rec_double = canonicalize_payload("&amp;#39;")
    assert rec_double.x_norm == "'"
    assert rec_double.decode_depth == 2


def test_adversarial_canonicalization_cases_and_zero_oracle_invariant() -> None:
    """Verify all adversarial tamper payloads and zero-oracle canonicalization invariants."""
    # 1. Malformed percent tamper (%U%N%I%O%N)
    rec_pct_bad = canonicalize_payload("%U%N%I%O%N")
    assert rec_pct_bad.pct_valid_count == 0
    assert rec_pct_bad.pct_bad_count == 5
    assert rec_pct_bad.decode_depth == 0
    assert rec_pct_bad.x_norm == "%u%n%i%o%n"

    # 2. MySQL versioned comment (/*!0UNION) — NEVER stripped or unwrapped
    rec_ver = canonicalize_payload("/*!0UNION")
    assert rec_ver.x_norm == "/*!0union"
    assert rec_ver.decode_depth == 0

    # 3. Other oracle-forbidden encodings MUST remain intact
    for payload, expected in [
        ("1/*comment*/UNION", "1/*comment*/union"),
        ("1+UNION+SELECT", "1+union+select"),
        ("%u0027", "%u0027"),
        ("0x61646d696e", "0x61646d696e"),
        ("CHAR(65,66)", "char(65,66)"),
    ]:
        rec = canonicalize_payload(payload)
        assert rec.x_norm == expected
        assert rec.decode_depth == 0

    # 4. Hash-comment + newline whitespace obfuscation + mixed case (1#r4mP\nUNION)
    rec_ws = canonicalize_payload("1#r4mP\nUNION")
    assert rec_ws.ws_obf_count == 1
    assert rec_ws.ws_total_count == 1
    assert rec_ws.x_norm == "1#r4mp union"
    # ASCII letters: r, m, P, U, N, I, O, N -> 8 chars, 7 pairs, 1 transition (m->P)
    assert math.isclose(rec_ws.case_alt_rate, 1.0 / 7.0, rel_tol=1e-12)

    # 5. Double & triple percent encoding (bounded R_max = 2)
    rec_d2 = canonicalize_payload("%2527")
    assert rec_d2.pct_valid_count == 1
    assert rec_d2.pct_bad_count == 0
    assert rec_d2.decode_depth == 2
    assert rec_d2.x_norm == "'"

    rec_d3 = canonicalize_payload("%252527")
    assert rec_d3.decode_depth == 2  # Capped at R_max = 2
    assert rec_d3.x_norm == "%27"

    # 6. Empty after NFKC + invisible/null stripping (\u200b\x00)
    rec_empty = canonicalize_payload("\u200b\x00")
    assert rec_empty.raw_len == 4  # 3 UTF-8 bytes (\u200b) + 1 byte (\x00)
    assert rec_empty.inv_stripped_count == 2
    assert rec_empty.decode_depth == 0
    assert rec_empty.x_norm == ""
    assert rec_empty.norm_hash == hashlib.sha256(b"").hexdigest()

    # 7. High-entropy benign JWT token stays structurally intact
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )
    rec_jwt = canonicalize_payload(jwt)
    assert rec_jwt.x_norm == jwt.lower()
    assert rec_jwt.decode_depth == 0
    assert rec_jwt.raw_entropy > 4.5
    assert rec_jwt.case_alt_rate > 0.3

    # 8. Decoded NBSP (&nbsp; / %C2%A0) is counted as ws_obf in Stage 3
    rec_nbsp = canonicalize_payload("1&nbsp;OR%C2%A01=1")
    assert rec_nbsp.ws_obf_count == 2
    assert rec_nbsp.ws_total_count == 2
    assert rec_nbsp.x_norm == "1 or 1=1"
    assert rec_nbsp.decode_depth == 1


def test_truncation_respects_utf8_byte_boundary() -> None:
    """Verify max_lex_bytes truncates cleanly without splitting multibyte UTF-8 sequences."""
    # 'é' is 2 bytes in UTF-8; 5 bytes should keep only 2 'é' chars (4 bytes)
    rec = canonicalize_payload("ééé", max_lex_bytes=5)
    assert rec.x_raw == "éé"
    assert rec.raw_len == 4
    assert rec.x_norm == "éé"


def test_budgeted_tokenization_preserves_middle_json_keys() -> None:
    """Verify multi-parameter dicts with M > 11 respect sum(b_m) <= 190 (RA-PP4)."""
    tok = _WhitespaceMockTokenizer()

    # M = 15: first key is huge filler (300 tokens), middle key (index 7) holds SQLi,
    # remaining keys are short benign values. Middle key must be 100% preserved!
    params_15 = [f"fill{i}" for i in range(15)]
    params_15[0] = " ".join(f"pad_{i}" for i in range(300))
    sqli_middle = "1' union select user password from users"
    params_15[7] = sqli_middle

    out_15 = tokenize_budgeted(params_15, tok, max_tokens=192)
    ids_15 = out_15["input_ids"]
    mask_15 = out_15["attention_mask"]
    assert len(ids_15) <= 192
    assert len(ids_15) - 2 <= 190
    assert len(mask_15) == len(ids_15)
    assert all(m == 1 for m in mask_15)
    assert ids_15[0] == 101 and ids_15[-1] == 102

    sqli_ids = tok.encode(sqli_middle, add_special_tokens=False)
    # Every token of the middle SQLi key must appear contiguously in ids_15
    found = any(
        ids_15[idx : idx + len(sqli_ids)] == sqli_ids
        for idx in range(len(ids_15) - len(sqli_ids) + 1)
    )
    assert found, "Middle JSON key SQLi tokens were dropped!"

    # M = 15 all oversized (50 tokens each): floor(190 / 15) = 12 each -> sum = 180 <= 190
    params_15_oversized = [" ".join(f"k{m}_t{j}" for j in range(50)) for m in range(15)]
    out_15_over = tokenize_budgeted(params_15_oversized, tok, max_tokens=192)
    assert len(out_15_over["input_ids"]) == 180 + 2
    assert len(out_15_over["input_ids"]) <= 192

    # M = 200 (> 190): allocates 1 token to the first 190 non-empty params -> exact 192 tokens
    params_200 = [f"p{i}_a p{i}_b p{i}_c" for i in range(200)]
    out_200 = tokenize_budgeted(params_200, tok, max_tokens=192)
    assert len(out_200["input_ids"]) == 192
    assert len(out_200["attention_mask"]) == 192
    # First token of param 0 and param 189 present; param 190 excluded
    assert tok.encode("p0_a", add_special_tokens=False)[0] == out_200["input_ids"][1]
    assert tok.encode("p189_a", add_special_tokens=False)[0] == out_200["input_ids"][190]


def test_budgeted_tokenization_single_param_head_tail_and_minimal_mock() -> None:
    """Verify single-parameter 128 head + 62 tail split and fallback cls/sep defaults."""
    tok = _WhitespaceMockTokenizer()
    long_single = " ".join(f"tok_{i}" for i in range(300))
    all_ids = tok.encode(long_single, add_special_tokens=False)

    out = tokenize_budgeted([long_single], tok, max_tokens=192)
    assert out["input_ids"] == [101, *all_ids[:128], *all_ids[-62:], 102]
    assert len(out["input_ids"]) == 192
    assert out["attention_mask"] == [1] * 192

    # Empty params & minimal tokenizer without cls_token_id/sep_token_id
    min_tok = _MinimalMockTokenizer()
    empty_out = tokenize_budgeted([], min_tok, max_tokens=192)
    assert empty_out == {"input_ids": [101, 102], "attention_mask": [1, 1]}
    short_out = tokenize_budgeted(["ab"], min_tok, max_tokens=192)
    assert short_out == {"input_ids": [101, ord("a"), ord("b"), 102], "attention_mask": [1] * 4}


def test_fastpath_batch_helpers_bit_identical_to_canonicalize_payload() -> None:
    """Verify canonicalize_series & canonicalize_norm_and_hash are 100% bit-identical."""
    samples = [
        "",
        "hello",
        "Hello World",
        "sElEcT 1 fRoM users",
        "1+UNION+SELECT",
        "/*!0UNION",
        "%U%N%I%O%N",
        "%2527",
        "%252527",
        "\uff0527",
        "%\u200b27",
        "\u200b\x00",
        "?a=1&not=2&para=3&reg=us&copy=1",
        "1#r4mP\nUNION",
        "  leading and  double  spaces  ",
        "tab\there\r\nnow\x0b\x0c",
        "ascii_sep\x1c\x1d\x1e\x1fend",
        "1&nbsp;OR&#x27;1&#39;=&#39;1",
        "aaaa",
        "A" * 5000,
        "é" * 2500,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    ]

    expected: list[CanonicalRecord] = [canonicalize_payload(s) for s in samples]
    df = canonicalize_series(samples)
    norms, hashes = canonicalize_norm_and_hash(samples)

    assert tuple(df.columns) == CANONICAL_COLUMNS
    assert len(df) == len(samples)
    assert len(norms) == len(samples)
    assert len(hashes) == len(samples)

    for idx, rec in enumerate(expected):
        row = df.iloc[idx]
        assert row["x_raw"] == rec.x_raw
        assert row["x_norm"] == rec.x_norm
        assert row["norm_hash"] == rec.norm_hash
        assert int(row["raw_len"]) == rec.raw_len
        assert _float_bits(float(row["raw_entropy"])) == _float_bits(rec.raw_entropy)
        assert _float_bits(float(row["case_alt_rate"])) == _float_bits(rec.case_alt_rate)
        assert int(row["pct_valid_count"]) == rec.pct_valid_count
        assert int(row["pct_bad_count"]) == rec.pct_bad_count
        assert int(row["inv_stripped_count"]) == rec.inv_stripped_count
        assert int(row["decode_depth"]) == rec.decode_depth
        assert int(row["ws_obf_count"]) == rec.ws_obf_count
        assert int(row["ws_total_count"]) == rec.ws_total_count
        # Lightweight streaming helper equivalence
        assert norms[idx] == rec.x_norm
        assert hashes[idx] == rec.norm_hash

    # Empty input returns 0-row DataFrame with exact schema
    empty_df = canonicalize_series([])
    assert tuple(empty_df.columns) == CANONICAL_COLUMNS
    assert len(empty_df) == 0


def test_fastpath_matches_full_unoptimized_reference() -> None:
    """Prove the pure-ASCII fast path is bit-identical to full Stages 0–3 execution."""
    import re
    import unicodedata
    import urllib.parse
    from collections import Counter

    fastpath_samples = [
        "",
        "a",
        "aaaa",
        "hello",
        "Hello World",
        "sElEcT 1 fRoM users",
        "1+UNION+SELECT",
        "/*!0UNION",
        "1' OR '1'='1'--",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    ]
    re_ws_obf = re.compile(r"[\t\n\r\v\f\xa0]")
    re_ws_tot = re.compile(r"[\s\x0b\x0c\xa0]")
    re_ws_col = re.compile(r"[\s\x0b\x0c\xa0]+")

    for s in fastpath_samples:
        rec = canonicalize_payload(s)
        raw_bytes = s.encode("utf-8")
        counts = Counter(raw_bytes)
        ref_ent = (
            0.0
            if len(counts) <= 1
            else -sum((c / len(raw_bytes)) * math.log2(c / len(raw_bytes)) for c in counts.values())
        )
        alphas = [ch for ch in s if "A" <= ch <= "Z" or "a" <= ch <= "z"]
        ref_case = (
            0.0
            if len(alphas) < 2
            else sum(a.isupper() != b.isupper() for a, b in zip(alphas, alphas[1:]))
            / (len(alphas) - 1)
        )
        s1 = unicodedata.normalize("NFKC", s)
        s2 = urllib.parse.unquote(s1)
        ref_norm = re_ws_col.sub(" ", s2).strip().lower()
        ref_hash = hashlib.sha256(ref_norm.encode("utf-8")).hexdigest()

        assert rec.x_raw == s
        assert rec.x_norm == ref_norm
        assert rec.norm_hash == ref_hash
        assert rec.raw_len == len(raw_bytes)
        assert _float_bits(rec.raw_entropy) == _float_bits(ref_ent)
        assert _float_bits(rec.case_alt_rate) == _float_bits(ref_case)
        assert rec.pct_valid_count == 0
        assert rec.pct_bad_count == 0
        assert rec.inv_stripped_count == 0
        assert rec.decode_depth == 0
        assert rec.ws_obf_count == len(re_ws_obf.findall(s2))
        assert rec.ws_total_count == len(re_ws_tot.findall(s2))


def test_cross_label_norm_hash_purge_drops_both_labels() -> None:
    """Verify conflicting norm_hash rows are globally purged, never kept under both labels."""
    from sqli_fusion.data.splits import purge_cross_label_conflicts

    payloads = [
        ("B_Sakila", 0, "  ADMIN  "),
        ("C_AdventureWorks", 1, "admin"),
        ("A_OurAirports", 0, "clean_benign"),
        ("D_OracleHR", 1, "1' OR 1=1--"),
    ]
    canon = canonicalize_series([p[2] for p in payloads])
    canon["domain"] = [p[0] for p in payloads]
    canon["label"] = [p[1] for p in payloads]

    clean_df, audit = purge_cross_label_conflicts(canon)
    assert audit["conflicting_norm_hashes"] == 1
    assert audit["purged_rows_total"] == 2
    assert audit["purged_rows_benign"] == 1
    assert audit["purged_rows_malicious"] == 1
    assert set(clean_df["x_norm"]) == {"clean_benign", "1' or 1=1--"}


def test_oof_block_a_prevents_in_sample_leakage() -> None:
    """Verify D_train row counts exclude its own StratifiedGroupKFold group."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    from sqli_fusion.features.lexical import (
        BlockALogOdds,
        extract_oof_lexical_features,
        tokenize_block_a,
    )
    from sqli_fusion.features.lexicons import V_SQL

    unique_kw = "gtid_subset"
    assert unique_kw in V_SQL

    # Construct 6 balanced (query_template_id, attack_id) groups:
    # - unique_kw appears ONLY in group ("tpl_unique", "atk_unique") (label=1).
    # - All other groups use neutral single-token vocab members ("select" for mal, "http" for ben)
    #   so the Laplace-only baseline for an unseen keyword in any balanced fold is cleanly tracked.
    rows: list[dict[str, object]] = [
        {
            "x_raw": f"{unique_kw} {unique_kw} {unique_kw}",
            "x_norm": f"{unique_kw} {unique_kw} {unique_kw}",
            "label": 1,
            "query_template_id": "tpl_unique",
            "attack_id": "atk_unique",
        },
        {
            "x_raw": unique_kw,
            "x_norm": unique_kw,
            "label": 1,
            "query_template_id": "tpl_unique",
            "attack_id": "atk_unique",
        },
    ]
    for g_idx in range(1, 5):
        rows.append(
            {
                "x_raw": "select",
                "x_norm": "select",
                "label": 1,
                "query_template_id": f"tpl_m{g_idx}",
                "attack_id": f"atk_m{g_idx}",
            }
        )
    for g_idx in range(5):
        rows.append(
            {
                "x_raw": "http",
                "x_norm": "http",
                "label": 0,
                "query_template_id": f"tpl_b{g_idx}",
                "attack_id": "",
            }
        )

    train_df = pd.DataFrame(rows)
    val_df = pd.DataFrame(
        [
            {
                "x_raw": unique_kw,
                "x_norm": unique_kw,
                "label": 1,
                "query_template_id": "tpl_val",
                "attack_id": "atk_val",
            }
        ]
    )

    X_train_scaled, eval_X, scaler_stats = extract_oof_lexical_features(
        train_df,
        {"D_val": val_df},
        n_folds=5,
        seed=42,
    )
    assert X_train_scaled.shape == (len(train_df), 30)
    assert X_train_scaled.dtype == np.float32
    assert np.isfinite(X_train_scaled).all()

    # Invert MaskedMeanStdTanhScaler on column 0 (f00_log_s_sql) for row 0
    mean0 = float(scaler_stats["mean"][0])
    std0 = float(scaler_stats["std"][0])
    mask0 = float(scaler_stats["mask"][0])
    sigma_floor = float(scaler_stats["sigma_floor"])
    bound = float(scaler_stats["tanh_bound"])
    assert mask0 == 1.0, "Expected f00_log_s_sql to be non-constant and unmasked"

    def _invert_f00(scaled_val: float) -> float:
        ratio = np.clip(float(scaled_val) / bound, -1.0 + 1e-7, 1.0 - 1e-7)
        return math.atanh(ratio) * bound * max(std0, sigma_floor) + mean0

    oof_row0_f00 = _invert_f00(float(X_train_scaled[0, 0]))
    val_row0_f00 = _invert_f00(float(eval_X["D_val"][0, 0]))

    # Recompute exact fold complement for row 0 under StratifiedGroupKFold
    groups = (
        train_df["query_template_id"].fillna("").astype(str)
        + "|"
        + train_df["attack_id"].fillna("").astype(str)
    ).to_numpy()
    labels = train_df["label"].to_numpy(dtype=np.int64)
    all_tokens = [tokenize_block_a(s) for s in train_df["x_norm"].tolist()]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    target_tr_idx = None
    for tr_idx, va_idx in splitter.split(np.zeros(len(train_df)), labels, groups):
        if 0 in va_idx:
            assert 1 in va_idx, "All rows of the same group must stay in the same fold"
            target_tr_idx = tr_idx
            break
    assert target_tr_idx is not None

    laplace_enc = BlockALogOdds().fit([all_tokens[i] for i in target_tr_idx], labels[target_tr_idx])
    assert laplace_enc.c_mal_.get(unique_kw, 0) == 0
    assert laplace_enc.c_ben_.get(unique_kw, 0) == 0
    laplace_f00 = laplace_enc.transform_one(all_tokens[0])[0]

    full_enc = BlockALogOdds().fit(all_tokens, labels)
    assert full_enc.c_mal_[unique_kw] == 4
    full_f00 = full_enc.transform_one(all_tokens[0])[0]

    # OOF row matches the Laplace-only complement (zero contribution from its own group)
    assert math.isclose(oof_row0_f00, laplace_f00, abs_tol=1e-5)
    # Full-fit BlockALogOdds strictly includes the group's counts and differs from OOF
    assert full_f00 > oof_row0_f00 + 0.05
    # D_val uses the full-fit encoder
    assert math.isclose(val_row0_f00, full_f00, abs_tol=1e-5)


def test_constant_feature_is_masked_not_crashing(caplog: pytest.LogCaptureFixture) -> None:
    """Verify sigma_j < 1e-6 logs and masks feature j to 0 without raising."""
    import logging

    import numpy as np

    from sqli_fusion.features.lexical import MaskedMeanStdTanhScaler
    from sqli_fusion.features.schema import EXPECTED_FEATURE_DIM, FEATURE_NAMES

    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(32, EXPECTED_FEATURE_DIM)).astype(np.float64)
    # Make one column all-zero and another column a non-zero constant
    X_train[:, 5] = 0.0
    X_train[:, 12] = 3.5

    scaler = MaskedMeanStdTanhScaler()
    with caplog.at_level(logging.WARNING, logger="sqli_fusion.features.lexical"):
        X_scaled = scaler.fit_transform(X_train)

    assert X_scaled.shape == (32, EXPECTED_FEATURE_DIM)
    assert X_scaled.dtype == np.float32
    assert np.isfinite(X_scaled).all()
    assert scaler.mask_ is not None
    assert scaler.mask_[5] == 0.0
    assert scaler.mask_[12] == 0.0
    assert np.all(X_scaled[:, 5] == 0.0)
    assert np.all(X_scaled[:, 12] == 0.0)

    warning_msgs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any(FEATURE_NAMES[5] in msg for msg in warning_msgs)
    assert any(FEATURE_NAMES[12] in msg for msg in warning_msgs)

    # Out-of-distribution non-zero values on masked columns must still scale to identically 0.0
    X_ood = rng.normal(loc=0.0, scale=1.0, size=(8, EXPECTED_FEATURE_DIM)).astype(np.float64)
    X_ood[:, 5] = 999.0
    X_ood[:, 12] = -123.45
    X_ood_scaled = scaler.transform(X_ood)
    assert X_ood_scaled.dtype == np.float32
    assert np.isfinite(X_ood_scaled).all()
    assert np.all(X_ood_scaled[:, 5] == 0.0)
    assert np.all(X_ood_scaled[:, 12] == 0.0)
