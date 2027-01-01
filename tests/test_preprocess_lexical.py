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


@pytest.mark.skip(reason="Pending Step 2 implementation (src/sqli_fusion/features/lexical.py)")
def test_oof_block_a_prevents_in_sample_leakage() -> None:
    """Verify D_train row counts exclude its own StratifiedGroupKFold group."""


@pytest.mark.skip(reason="Pending Step 2 implementation (src/sqli_fusion/features/lexical.py)")
def test_constant_feature_is_masked_not_crashing() -> None:
    """Verify sigma_j < 1e-6 logs and masks feature j to 0 without raising."""
