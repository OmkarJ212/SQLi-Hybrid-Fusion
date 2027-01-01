"""Zero-leakage split construction, admin exclusion, and LOFO manifests (Step 1)."""

from __future__ import annotations

import gc
import hashlib
import html
import logging
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd

from sqli_fusion import SPEC_VERSION
from sqli_fusion.config import ProjectConfig, compute_config_hash, validate_config
from sqli_fusion.provenance import atomic_write_json, sha256_file, utc_now_iso

logger = logging.getLogger(__name__)

SOURCE_DOMAINS: tuple[str, ...] = ("B_Sakila", "C_AdventureWorks", "D_OracleHR")
HELD_OUT_DOMAIN: str = "A_OurAirports"

LIGHTWEIGHT_COLUMNS: tuple[str, ...] = (
    "domain",
    "label",
    "x_raw",
    "x_norm",
    "norm_hash",
    "query_template_id",
    "attack_id",
    "attack_technique",
    "attack_stage",
    "attack_status",
    "statement_type",
    "tamper_method",
    "tamper_family",
)

SUSPICIOUS_AUDIT_COLUMNS: tuple[str, ...] = (
    "domain",
    "query_template_id",
    "attack_id",
    "attack_technique",
    "attack_stage",
    "attack_status",
    "tamper_method",
    "x_raw",
    "x_norm",
    "len_x_norm",
)

ADMIN_NAME_RE = re.compile(r"(?i)(^|[-_])(admin|adm)([-_]|$|\d)")
SQL_METACHAR_RE = re.compile(r"['\";()=<>/*#-]")
CORE_SQL_KEYWORD_RE = re.compile(
    r"(?i)\b(?:select|union|where|from|sleep|benchmark|order|group|having|"
    r"drop|insert|update|delete|and|or|xor|rlike|between|concat|char|unhex|"
    r"version|database|information_schema)\b"
)

# Stage 2/3 RFC helpers used locally only as fallback inside audit_trivial_tampers
_INVISIBLE_RE = re.compile(r"[\x00\u200b-\u200d\ufeff\u00ad]")
_HTML_ENTITY_RE = re.compile(r"&(?:#\d{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z]{2,12});")
_WS_COLLAPSE_RE = re.compile(r"[\s\x0b\x0c\xa0]+")
_WS_OBF_OR_MULTI_RE = re.compile(r"[\t\n\r\v\f\xa0]| {2,}")
_RESIDUAL_COMMENT_ENC_RE = re.compile(
    r"/\*!|/\*|\*/|%u[0-9a-fA-F]{4}|%[0-9a-fA-F]{2}|%(?![0-9a-fA-F]{2})"
)
_PLUS_GLUE_RE = re.compile(r"(?:\+[a-z0-9_(]|[a-z0-9_)]\+|['\"]\+)")
_MID_DASH_RAW_RE = re.compile(r"--[\r\n]")
_MID_DASH_NORM_RE = re.compile(r"--\s+[a-z(]")
_HASH_SUB_RAW_RE = re.compile(r"#[^\r\n]*[\r\n]")
_HASH_SUB_NORM_RE = re.compile(r"#\S+\s+[a-z(]")
_SYNTAX_REWRITE_RE = re.compile(
    r"\b(?:between|like|rlike)\b|"
    r"\b(?:greatest|isnull|elt|char)\s*\(|"
    r"\blimit\s+\d+\s+offset\b|"
    r"\b(?:mid|substring|substr)\s*\([^;]*\bfrom\b[^;]*\bfor\b"
)
_SQL_LOWER_KW_RE = re.compile(
    r"\b(?:select|union|where|from|order|group|having|sleep|benchmark|waitfor|and|or)\b"
)
_MIXED_CASE_WORD_RE = re.compile(r"[a-z][A-Z]|[A-Z][a-z]")
_HEX_LITERAL_RE = re.compile(r"\b0x[0-9a-f]{2,}\b")
_H3_SQL_HOMONYM_RE = re.compile(
    r"(?i)(?:\b(?:select|from|where|order|group|union|update|drop|table|or|and)\b|')"
)


_NULL_STR_SENTINELS = frozenset({"", "nan", "none", "null"})


def _clean_str_series(series: pd.Series, *, default: str = "") -> pd.Series:
    """Convert a Series to stripped strings, replacing NA/null sentinels with default."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        mapped_cats = np.empty(len(cats), dtype=object)
        for idx, cat in enumerate(cats):
            s = str(cat).strip()
            mapped_cats[idx] = default if s.lower() in _NULL_STR_SENTINELS else s
        codes = series.cat.codes.to_numpy()
        out = np.full(len(series), default, dtype=object)
        valid = codes >= 0
        if np.any(valid):
            out[valid] = mapped_cats[codes[valid]]
        return pd.Series(out, index=series.index, dtype=object)
    cleaned = series.astype(object).where(series.notna(), default).astype(str).str.strip()
    null_mask = cleaned.str.lower().isin(_NULL_STR_SENTINELS)
    return cleaned.where(~null_mask, default)


def _clean_categorical_series(
    series: pd.Series,
    *,
    default: str = "",
    lowercase: bool = False,
) -> pd.Series:
    """Clean strings into a compact sorted Categorical in O(#unique) time and memory."""
    cat_series = (
        series
        if isinstance(series.dtype, pd.CategoricalDtype)
        else series.astype("category")
    )
    old_cats = cat_series.cat.categories
    old_codes = cat_series.cat.codes.to_numpy()

    cleaned_old: list[str] = []
    for val in old_cats:
        s = str(val).strip()
        if s.lower() in _NULL_STR_SENTINELS:
            s = default
        elif lowercase:
            s = s.lower()
        cleaned_old.append(s)

    default_norm = default.lower() if lowercase else default
    unique_cats = sorted(set(cleaned_old) | {default_norm})
    cat_to_new_code = {c: i for i, c in enumerate(unique_cats)}
    default_code = cat_to_new_code[default_norm]

    remap = np.array([cat_to_new_code[c] for c in cleaned_old], dtype=np.int32)
    new_codes = np.full(len(old_codes), default_code, dtype=np.int32)
    valid = old_codes >= 0
    if np.any(valid):
        new_codes[valid] = remap[old_codes[valid]]

    return pd.Series(
        pd.Categorical.from_codes(new_codes, categories=unique_cats),
        index=series.index,
    )


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a CSV file via sibling .tmp + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp_path, target)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a Parquet file via sibling .tmp + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    os.replace(tmp_path, target)


def _derive_seed(base_seed: int, *tags: str) -> int:
    """Deterministically derive a 32-bit integer seed from a base seed and string tags."""
    payload = "|".join([str(base_seed), *tags]).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def _compute_decode_depth_fast(x_raw: str, max_lex_bytes: int = 4096) -> int:
    """Compute Stage 2 RFC percent/semicolon-HTML decode depth (0, 1, or 2)."""
    if "%" not in x_raw and "&" not in x_raw:
        return 0
    s = x_raw.encode("utf-8", errors="replace")[:max_lex_bytes].decode("utf-8", errors="replace")
    s = unicodedata.normalize("NFKC", s)
    s = _INVISIBLE_RE.sub("", s)
    depth = 0
    for _ in range(2):
        nxt = unquote(s)
        nxt = _HTML_ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), nxt)
        if nxt == s:
            break
        s = nxt
        depth += 1
    return depth


def _case_alt_rate(s: str) -> float:
    """Compute alphabetic case-alternation rate on s."""
    alphas = [ch for ch in s if ch.isalpha()]
    if len(alphas) < 2:
        return 0.0
    switches = sum(1 for a, b in zip(alphas, alphas[1:]) if a.isupper() != b.isupper())
    return switches / (len(alphas) - 1)


def purge_cross_label_conflicts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Globally drop every norm_hash occurring with both label=0 and label=1."""
    if "norm_hash" not in df.columns or "label" not in df.columns:
        raise KeyError("DataFrame must contain 'norm_hash' and 'label' columns.")

    labels = df["label"].astype(int)
    hashes_0 = set(df.loc[labels == 0, "norm_hash"].dropna().unique())
    hashes_1 = set(df.loc[labels == 1, "norm_hash"].dropna().unique())
    conflict_hashes = hashes_0 & hashes_1

    conflict_mask = df["norm_hash"].isin(conflict_hashes)
    clean_df = df.loc[~conflict_mask].copy()

    rem_labels = clean_df["label"].astype(int)
    rem_0 = set(clean_df.loc[rem_labels == 0, "norm_hash"].dropna().unique())
    rem_1 = set(clean_df.loc[rem_labels == 1, "norm_hash"].dropna().unique())
    assert len(rem_0 & rem_1) == 0, "Cross-label norm_hash conflicts remain after purge."

    samples: list[str] = []
    if conflict_hashes and "x_norm" in df.columns:
        sample_df = (
            df.loc[conflict_mask, ["norm_hash", "x_norm"]]
            .drop_duplicates(subset=["norm_hash"], keep="first")
            .sort_values("norm_hash", kind="mergesort")
            .head(10)
        )
        samples = [str(val)[:120] for val in sample_df["x_norm"].tolist()]

    audit: dict[str, Any] = {
        "conflicting_norm_hashes": int(len(conflict_hashes)),
        "purged_rows_total": int(conflict_mask.sum()),
        "purged_rows_benign": int((conflict_mask & (labels == 0)).sum()),
        "purged_rows_malicious": int((conflict_mask & (labels == 1)).sum()),
        "remaining_rows": int(len(clean_df)),
        "sample_conflicting_x_norm": samples,
    }
    return clean_df, audit


def exclude_shared_admin_templates(
    df: pd.DataFrame,
    *,
    expected_shared: int = 14,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Globally exclude administrative/shared templates across Domains A-D."""
    if "domain" not in df.columns or "query_template_id" not in df.columns:
        raise KeyError("DataFrame must contain 'domain' and 'query_template_id' columns.")

    tids = _clean_str_series(df["query_template_id"], default="")
    non_empty = tids != ""

    # Reason 1: statement_type == "admin"
    if "statement_type" in df.columns:
        stmt_admin_mask = (
            df["statement_type"].fillna("").astype(str).str.strip().str.lower() == "admin"
        )
    else:
        stmt_admin_mask = pd.Series(False, index=df.index)
    ids_stmt_admin = set(tids.loc[stmt_admin_mask & non_empty].unique())

    # Reason 2: query_template_id appearing in > 1 distinct domain
    tmp_dom_tid = pd.DataFrame({"domain": df["domain"].astype(str), "tid": tids})
    tmp_dom_tid = tmp_dom_tid.loc[non_empty]
    if not tmp_dom_tid.empty:
        dom_counts = tmp_dom_tid.groupby("tid", observed=True)["domain"].nunique()
        ids_cross_domain = set(dom_counts.loc[dom_counts > 1].index.tolist())
    else:
        ids_cross_domain = set()

    # Reason 3: query_template_id matching admin/adm pattern
    unique_tids = tids.loc[non_empty].unique().tolist()
    ids_name_match = {tid for tid in unique_tids if ADMIN_NAME_RE.search(tid)}

    removed_set = ids_stmt_admin | ids_cross_domain | ids_name_match
    remove_mask = stmt_admin_mask | tids.isin(removed_set)
    clean_df = df.loc[~remove_mask].copy()

    # Assert 0% pairwise query_template_id overlap across all domains (including A vs B/C/D)
    clean_tids = _clean_str_series(clean_df["query_template_id"], default="")
    domain_templates: dict[str, set[str]] = {}
    for dom, idx in clean_df.groupby("domain", observed=True).groups.items():
        dom_tids = set(clean_tids.loc[idx].unique()) - {""}
        domain_templates[str(dom)] = dom_tids

    dom_names = sorted(domain_templates.keys())
    for i, d1 in enumerate(dom_names):
        for d2 in dom_names[i + 1 :]:
            overlap = domain_templates[d1] & domain_templates[d2]
            assert len(overlap) == 0, (
                f"Non-zero query_template_id overlap between {d1} and {d2}: "
                f"{sorted(overlap)[:10]}"
            )

    if HELD_OUT_DOMAIN in domain_templates:
        other_tids: set[str] = set()
        for dom, tset in domain_templates.items():
            if dom != HELD_OUT_DOMAIN:
                other_tids |= tset
        overlap_a = domain_templates[HELD_OUT_DOMAIN] & other_tids
        assert len(overlap_a) == 0, (
            f"Non-zero Domain A template overlap with B/C/D: {sorted(overlap_a)[:10]}"
        )

    admin_audit: dict[str, Any] = {
        "expected_shared": int(expected_shared),
        "removed_template_count": int(len(removed_set)),
        "removed_template_ids": sorted(removed_set),
        "removed_by_reason": {
            "statement_type_admin": sorted(ids_stmt_admin),
            "cross_domain_shared": sorted(ids_cross_domain),
            "name_match": sorted(ids_name_match),
        },
        "removed_rows": int(remove_mask.sum()),
        "remaining_rows": int(len(clean_df)),
        "remaining_templates_by_domain": {
            dom: int(len(tset)) for dom, tset in sorted(domain_templates.items())
        },
    }
    return clean_df, admin_audit


def export_suspicious_attack_audit(
    df: pd.DataFrame,
    out_csv: Path,
    *,
    n: int = 200,
    max_len: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Export stratified short non-metacharacter label=1 rows for manual noise inspection."""
    attacks = df.loc[df["label"].astype(int) == 1].copy()
    total_attacks = int(len(attacks))

    if total_attacks == 0:
        empty_out = pd.DataFrame(columns=list(SUSPICIOUS_AUDIT_COLUMNS))
        _atomic_write_csv(empty_out, out_csv)
        return {
            "total_attacks": 0,
            "total_suspicious_rows": 0,
            "suspicious_rate": 0.0,
            "exported_rows": 0,
            "out_csv": str(Path(out_csv)),
        }

    x_norm_s = attacks["x_norm"].fillna("").astype(str)
    len_s = x_norm_s.str.len()
    has_meta = x_norm_s.str.contains(SQL_METACHAR_RE, regex=True, na=False)
    has_kw = x_norm_s.str.contains(CORE_SQL_KEYWORD_RE, regex=True, na=False)
    suspicious_mask = (len_s <= int(max_len)) & (~has_meta) & (~has_kw)

    suspicious = attacks.loc[suspicious_mask].copy()
    total_suspicious = int(len(suspicious))

    if total_suspicious == 0 or n <= 0:
        sampled = pd.DataFrame(columns=list(SUSPICIOUS_AUDIT_COLUMNS))
    else:
        for col in SUSPICIOUS_AUDIT_COLUMNS:
            if col == "len_x_norm":
                continue
            if col not in suspicious.columns:
                suspicious[col] = ""
        suspicious["len_x_norm"] = suspicious["x_norm"].fillna("").astype(str).str.len()
        suspicious["_stratum_dom"] = _clean_str_series(suspicious["domain"], default="unknown")
        suspicious["_stratum_tech"] = _clean_str_series(
            suspicious["attack_technique"], default="unknown"
        )

        # Deterministic pre-sort before stratified sampling
        sort_cols = [
            c
            for c in ("_stratum_dom", "_stratum_tech", "norm_hash", "x_raw")
            if c in suspicious.columns
        ]
        suspicious = suspicious.sort_values(sort_cols, kind="mergesort")

        if total_suspicious <= n:
            sampled = suspicious
        else:
            grouped = list(suspicious.groupby(["_stratum_dom", "_stratum_tech"], sort=True))
            stratum_sizes = [len(g) for _, g in grouped]
            num_strata = len(grouped)
            rng = np.random.default_rng(seed)

            if num_strata <= n:
                alloc = [1] * num_strata
                rem = n - num_strata
                caps = [sz - 1 for sz in stratum_sizes]
            else:
                alloc = [0] * num_strata
                rem = n
                caps = list(stratum_sizes)

            total_cap = sum(caps)
            if rem > 0 and total_cap > 0:
                exact = [rem * (c / total_cap) for c in caps]
                adds = [min(c, int(e)) for c, e in zip(caps, exact)]
                alloc = [a + b for a, b in zip(alloc, adds)]
                leftover = n - sum(alloc)
                if leftover > 0:
                    remainders = sorted(
                        range(num_strata),
                        key=lambda i: (-(exact[i] - adds[i]), i),
                    )
                    for idx_s in remainders:
                        if leftover <= 0:
                            break
                        if alloc[idx_s] < stratum_sizes[idx_s]:
                            alloc[idx_s] += 1
                            leftover -= 1

            parts: list[pd.DataFrame] = []
            for (_, grp), k_take in zip(grouped, alloc):
                if k_take <= 0:
                    continue
                if k_take >= len(grp):
                    parts.append(grp)
                else:
                    perm = rng.permutation(len(grp))[:k_take]
                    parts.append(grp.iloc[np.sort(perm)])
            sampled = pd.concat(parts, ignore_index=True)

        sampled = sampled.loc[:, list(SUSPICIOUS_AUDIT_COLUMNS)]

    _atomic_write_csv(sampled, out_csv)
    return {
        "total_attacks": total_attacks,
        "total_suspicious_rows": total_suspicious,
        "suspicious_rate": float(total_suspicious / total_attacks) if total_attacks > 0 else 0.0,
        "exported_rows": int(len(sampled)),
        "out_csv": str(Path(out_csv)),
    }


def audit_trivial_tampers(df: pd.DataFrame, *, threshold: float = 0.80) -> dict[str, Any]:
    """Empirically flag tampers with >= threshold x_norm canonicalization erasure rate."""
    attacks = df.loc[df["label"].astype(int) == 1].copy()
    if attacks.empty:
        return {
            "threshold": float(threshold),
            "total_attack_rows": 0,
            "none_row_count": 0,
            "tamper_count": 0,
            "trivial_tampers": [],
            "non_trivial_tampers": [],
            "per_tamper": {},
        }

    if "tamper_method" in attacks.columns:
        tampers = _clean_str_series(attacks["tamper_method"], default="none").str.lower()
    else:
        tampers = pd.Series("none", index=attacks.index)
    attacks["_tamper_clean"] = tampers

    has_tech = "attack_technique" in attacks.columns
    if has_tech:
        attacks["_tech_clean"] = _clean_str_series(attacks["attack_technique"], default="")
    else:
        attacks["_tech_clean"] = ""

    none_df = attacks.loc[attacks["_tamper_clean"] == "none"]
    global_none_hashes = set(none_df["norm_hash"].dropna().unique())
    tech_none_hashes: dict[str, set[str]] = {}
    if has_tech and not none_df.empty:
        for tech, grp in none_df.groupby("_tech_clean", observed=True):
            if tech:
                tech_none_hashes[str(tech)] = set(grp["norm_hash"].dropna().unique())

    has_decode_col = "decode_depth" in attacks.columns
    per_tamper: dict[str, dict[str, Any]] = {}
    trivial_tampers: list[str] = []
    non_trivial_tampers: list[str] = []

    other_df = attacks.loc[attacks["_tamper_clean"] != "none"]
    for tamper_name, grp in other_df.groupby("_tamper_clean", sort=True, observed=True):
        row_count = int(len(grp))
        if row_count == 0:
            continue

        x_raw_list = grp["x_raw"].fillna("").astype(str).tolist()
        x_norm_list = grp["x_norm"].fillna("").astype(str).tolist()
        hash_list = grp["norm_hash"].fillna("").astype(str).tolist()
        tech_list = grp["_tech_clean"].tolist()
        if has_decode_col:
            decode_list = grp["decode_depth"].fillna(0).astype(int).tolist()
            weighted_items = Counter(
                zip(x_raw_list, x_norm_list, hash_list, tech_list, decode_list)
            )
        else:
            weighted_items = Counter(zip(x_raw_list, x_norm_list, hash_list, tech_list))

        exact_none_hits = 0
        global_none_hits = 0
        case_ws_only_hits = 0
        rfc_decode_only_hits = 0
        pct_or_ws_case_erased_hits = 0

        for key, cnt in weighted_items.items():
            if has_decode_col:
                raw, norm, nhash, tech, dec_depth = key
            else:
                raw, norm, nhash, tech = key
                dec_depth = _compute_decode_depth_fast(raw)

            in_global = nhash in global_none_hashes
            if in_global:
                global_none_hits += cnt

            if tech and tech in tech_none_hashes:
                if nhash in tech_none_hashes[tech]:
                    exact_none_hits += cnt
            elif in_global:
                exact_none_hits += cnt

            collapsed = _WS_COLLAPSE_RE.sub(" ", raw).strip().lower()
            is_case_ws_only = (collapsed == norm) and (raw != norm)
            if is_case_ws_only:
                case_ws_only_hits += cnt

            has_residual_comment_enc = bool(_RESIDUAL_COMMENT_ENC_RE.search(norm))
            has_non_ascii = not norm.isascii()

            is_rfc_decode_only = (
                dec_depth > 0 and (not has_residual_comment_enc) and (not has_non_ascii)
            )
            if is_rfc_decode_only:
                rfc_decode_only_hits += cnt

            has_structural_obf = (
                has_residual_comment_enc
                or has_non_ascii
                or bool(_PLUS_GLUE_RE.search(norm))
                or bool(_MID_DASH_RAW_RE.search(raw))
                or bool(_MID_DASH_NORM_RE.search(norm))
                or bool(_HASH_SUB_RAW_RE.search(raw))
                or bool(_HASH_SUB_NORM_RE.search(norm))
            )
            has_obf_marker = has_structural_obf or bool(_SYNTAX_REWRITE_RE.search(norm))

            if is_rfc_decode_only and not has_structural_obf:
                pct_or_ws_case_erased_hits += cnt
            elif not has_structural_obf:
                has_ws_obf = bool(_WS_OBF_OR_MULTI_RE.search(raw))
                has_alpha = any(ch.isalpha() for ch in raw)
                has_mixed_word = bool(_MIXED_CASE_WORD_RE.search(raw)) and (
                    _case_alt_rate(raw) >= 0.25
                )
                is_all_upper = has_alpha and (raw == raw.upper()) and (raw != norm)
                has_lower_sql_kw = bool(_SQL_LOWER_KW_RE.search(raw))
                is_all_lower_sql = has_alpha and (raw == raw.lower()) and has_lower_sql_kw
                is_sqlmap_lowercased_kw = (
                    has_alpha and has_lower_sql_kw and (not has_obf_marker)
                )
                if has_ws_obf:
                    pct_or_ws_case_erased_hits += cnt
                elif (not has_obf_marker) and (
                    has_mixed_word or is_all_upper or is_all_lower_sql
                ):
                    pct_or_ws_case_erased_hits += cnt
                elif is_sqlmap_lowercased_kw and (raw != norm):
                    pct_or_ws_case_erased_hits += cnt

        exact_rate = exact_none_hits / row_count
        global_rate = global_none_hits / row_count
        case_ws_rate = case_ws_only_hits / row_count
        rfc_decode_rate = rfc_decode_only_hits / row_count
        erased_clean_rate = pct_or_ws_case_erased_hits / row_count
        erasure_rate = max(exact_rate, erased_clean_rate)
        is_trivial = erasure_rate >= float(threshold)

        per_tamper[str(tamper_name)] = {
            "row_count": row_count,
            "exact_none_hash_match_rate": round(exact_rate, 6),
            "global_none_hash_match_rate": round(global_rate, 6),
            "case_ws_only_diff_rate": round(case_ws_rate, 6),
            "rfc_decode_only_rate": round(rfc_decode_rate, 6),
            "pct_or_ws_case_erased_rate": round(erased_clean_rate, 6),
            "erasure_rate": round(erasure_rate, 6),
            "trivial_rfc_canonicalized": bool(is_trivial),
        }
        if is_trivial:
            trivial_tampers.append(str(tamper_name))
        else:
            non_trivial_tampers.append(str(tamper_name))

    return {
        "threshold": float(threshold),
        "total_attack_rows": int(len(attacks)),
        "none_row_count": int(len(none_df)),
        "tamper_count": int(len(per_tamper)),
        "trivial_tampers": sorted(trivial_tampers),
        "non_trivial_tampers": sorted(non_trivial_tampers),
        "per_tamper": per_tamper,
    }


def _allocate_templates_exact(
    template_ids: list[str] | set[str],
    target_counts: dict[str, int],
    *,
    seed: int = 42,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Deterministically partition unique template IDs via exact or proportional integer counts."""
    unique_ids = sorted({str(t) for t in template_ids if str(t)})
    keys = list(target_counts.keys())
    n_actual = len(unique_ids)
    n_expected = sum(int(v) for v in target_counts.values())

    if n_actual < len(keys):
        raise ValueError(
            f"Cannot partition {n_actual} unique templates into {len(keys)} non-empty buckets "
            f"({keys})."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_actual)
    shuffled = [unique_ids[int(i)] for i in perm]

    if n_actual == n_expected:
        alloc = {k: int(target_counts[k]) for k in keys}
        exact_match = True
    else:
        exact_match = False
        alloc = {k: 1 for k in keys}
        rem = n_actual - len(keys)
        weights = {k: max(1, int(target_counts[k])) for k in keys}
        w_sum = sum(weights.values())
        exact_adds = {k: rem * (weights[k] / w_sum) for k in keys}
        for k in keys:
            alloc[k] += int(exact_adds[k])
        leftover = n_actual - sum(alloc.values())
        if leftover > 0:
            order = sorted(
                keys,
                key=lambda k: (-(exact_adds[k] - int(exact_adds[k])), keys.index(k)),
            )
            for k in order[:leftover]:
                alloc[k] += 1

    partitions: dict[str, list[str]] = {}
    cursor = 0
    for k in keys:
        count = alloc[k]
        partitions[k] = sorted(shuffled[cursor : cursor + count])
        cursor += count

    # Verify non-empty, pairwise disjoint, and complete
    seen: set[str] = set()
    for k in keys:
        part_set = set(partitions[k])
        assert len(part_set) > 0, f"Empty template partition for bucket '{k}'."
        assert len(seen & part_set) == 0, f"Overlapping template partition for bucket '{k}'."
        seen |= part_set
    assert seen == set(unique_ids), "Template partition union mismatch."

    meta = {
        "exact_config_match": exact_match,
        "expected_total": int(n_expected),
        "actual_total": int(n_actual),
        "expected_counts": {k: int(v) for k, v in target_counts.items()},
        "actual_counts": {k: int(len(partitions[k])) for k in keys},
    }
    return partitions, meta


def _split_tampers_by_family(
    observed_attack_tampers: set[str],
    tamper_families: dict[str, list[str]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically assign observed tampers to T_train / T_val / T_test_unseen per family."""
    tamper_to_family: dict[str, str] = {}
    for fam, members in tamper_families.items():
        for m in members:
            tamper_to_family[str(m).strip().lower()] = str(fam)

    observed_clean = {str(t).strip().lower() for t in observed_attack_tampers if str(t).strip()}
    family_observed: dict[str, list[str]] = {str(fam): [] for fam in tamper_families}
    unmapped: list[str] = []

    for tamper in sorted(observed_clean):
        if tamper == "none":
            continue
        fam = tamper_to_family.get(tamper)
        if fam is None:
            unmapped.append(tamper)
        else:
            family_observed[fam].append(tamper)

    if unmapped:
        family_observed["F_unmapped"] = sorted(unmapped)

    t_train: list[str] = ["none"]
    t_val: list[str] = []
    t_test_unseen: list[str] = []
    per_family_split: dict[str, dict[str, list[str]]] = {}

    for fam in sorted(family_observed.keys()):
        members = sorted(family_observed[fam])
        m = len(members)
        if m == 0:
            per_family_split[fam] = {"T_train": [], "T_val": [], "T_test_unseen": []}
            continue

        rng = np.random.default_rng(_derive_seed(seed, "tamper_split", fam))
        shuffled = [members[int(i)] for i in rng.permutation(m)]

        if m == 1:
            fam_train, fam_val, fam_test = [], [], members
        elif m == 2:
            if fam == "F5_case_or_none":
                fam_train, fam_val, fam_test = [shuffled[0]], [shuffled[1]], []
            else:
                fam_train, fam_val, fam_test = [shuffled[0]], [], [shuffled[1]]
        elif fam == "F1_whitespace" and set(members) == {
            "multiplespaces",
            "space2mysqlblank",
            "space2comment",
        }:
            fam_train = ["multiplespaces"]
            fam_val = ["space2mysqlblank"]
            fam_test = ["space2comment"]
        else:
            n_train = max(1, int(round(0.60 * m)))
            n_val = max(1, int(round(0.20 * m)))
            n_test = m - n_train - n_val
            while n_test < 1:
                if n_train > 1:
                    n_train -= 1
                else:
                    n_val -= 1
                n_test = m - n_train - n_val
            fam_train = sorted(shuffled[:n_train])
            fam_val = sorted(shuffled[n_train : n_train + n_val])
            fam_test = sorted(shuffled[n_train + n_val :])

        t_train.extend(fam_train)
        t_val.extend(fam_val)
        t_test_unseen.extend(fam_test)
        per_family_split[fam] = {
            "T_train": fam_train,
            "T_val": fam_val,
            "T_test_unseen": fam_test,
        }

    t_train_set = set(t_train)
    t_val_set = set(t_val)
    t_test_set = set(t_test_unseen)
    assert len(t_train_set & t_val_set) == 0, "Tamper overlap between T_train and T_val."
    assert len(t_train_set & t_test_set) == 0, "Tamper overlap between T_train and T_test_unseen."
    assert len(t_val_set & t_test_set) == 0, "Tamper overlap between T_val and T_test_unseen."

    return {
        "seed": int(seed),
        "T_train": sorted(t_train_set),
        "T_val": sorted(t_val_set),
        "T_test_unseen": sorted(t_test_set),
        "unmapped_tampers": sorted(unmapped),
        "per_family": per_family_split,
        "tamper_to_family": {
            **tamper_to_family,
            **{t: "F_unmapped" for t in unmapped},
        },
    }


def _partition_attack_ids(
    attacks_df: pd.DataFrame,
    bucket_masks: dict[str, pd.Series],
    *,
    priority_order: tuple[str, ...],
) -> dict[str, set[str]]:
    """Assign each non-empty attack_id strictly to at most one split bucket (0% overlap)."""
    buckets: dict[str, set[str]] = {name: set() for name in priority_order}
    if attacks_df.empty:
        return buckets

    atk_s = _clean_str_series(attacks_df["attack_id"], default="")
    valid_mask = atk_s != ""
    if not valid_mask.any():
        return buckets

    counts_by_bucket: dict[str, dict[str, int]] = {}
    all_ids: set[str] = set()
    for name in priority_order:
        mask = valid_mask & bucket_masks[name]
        vc = atk_s.loc[mask].value_counts()
        counts_dict = {str(k): int(v) for k, v in vc.items() if int(v) > 0}
        counts_by_bucket[name] = counts_dict
        all_ids.update(counts_dict.keys())

    # Deterministic tie-breaking: maximize eligible count, then priority_order (rarer splits first)
    prio_rank = {name: idx for idx, name in enumerate(priority_order)}
    for aid in sorted(all_ids):
        best_bucket = max(
            priority_order,
            key=lambda b: (counts_by_bucket[b].get(aid, 0), -prio_rank[b]),
        )
        if counts_by_bucket[best_bucket].get(aid, 0) > 0:
            buckets[best_bucket].add(aid)

    # Assert strict pairwise disjointness
    for i, b1 in enumerate(priority_order):
        for b2 in priority_order[i + 1 :]:
            assert len(buckets[b1] & buckets[b2]) == 0, (
                f"attack_id overlap between {b1} and {b2}!"
            )
    return buckets


def _even_domain_quotas(total: int, domains: list[str]) -> dict[str, int]:
    """Divide integer total as evenly as possible across ordered domains."""
    k = len(domains)
    base, rem = divmod(int(total), k)
    return {d: base + (1 if i < rem else 0) for i, d in enumerate(domains)}


def _apply_caps_and_sample_cell(
    cell_df: pd.DataFrame,
    target_n: int,
    *,
    is_attack: bool,
    attack_id_cap: int | None,
    template_id_cap: int | None,
    seed: int,
) -> tuple[pd.DataFrame | None, int]:
    """Apply caps to a single (domain, label) cell and round-robin sample target_n rows."""
    if target_n <= 0:
        return cell_df.iloc[:0].copy(), int(len(cell_df))
    if cell_df.empty:
        return None, 0

    sort_cols = [
        c
        for c in ("norm_hash", "query_template_id", "attack_id", "x_raw")
        if c in cell_df.columns
    ]
    work = cell_df.sort_values(sort_cols, kind="mergesort")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(work))
    work = work.iloc[perm].copy()

    if is_attack and attack_id_cap is not None:
        atk_clean = _clean_str_series(work["attack_id"], default="")
        atk_key = atk_clean.where(
            atk_clean != "",
            pd.Series([f"__anon_{i}" for i in range(len(work))], index=work.index),
        )
        keep_atk = work.groupby(atk_key, sort=False).cumcount() < int(attack_id_cap)
        work = work.loc[keep_atk]

    if template_id_cap is not None and not work.empty:
        tid_clean = _clean_str_series(work["query_template_id"], default="__no_tid")
        keep_tid = work.groupby(tid_clean, sort=False).cumcount() < int(template_id_cap)
        work = work.loc[keep_tid]

    avail = int(len(work))
    if avail < target_n:
        return None, avail

    # Round-robin selection across templates (and tampers for attacks) for maximum diversity
    if is_attack and "tamper_method" in work.columns:
        rr_rank = work.groupby(
            ["tamper_method", "query_template_id"], sort=False, observed=True
        ).cumcount()
    else:
        rr_rank = work.groupby("query_template_id", sort=False, observed=True).cumcount()

    rand_tie = rng.random(avail)
    order = np.lexsort((rand_tie, rr_rank.to_numpy()))
    selected = work.iloc[order[:target_n]].copy()
    return selected, avail


def _cap_schedule(
    attack_id_caps: list[int | None],
    template_id_caps: list[int | None],
    *,
    is_attack: bool,
) -> list[tuple[int | None, int | None]]:
    """Build strictly ordered cap-relaxation schedule per Spec §1.4."""
    default_tmpl = template_id_caps[0]
    if not is_attack:
        return [(None, tc) for tc in template_id_caps]

    schedule: list[tuple[int | None, int | None]] = []
    for ac in attack_id_caps:
        schedule.append((ac, default_tmpl))
    last_ac = attack_id_caps[-1]
    for tc in template_id_caps[1:]:
        schedule.append((last_ac, tc))
    return schedule


def _sample_cell_with_cap_hierarchy(
    cell_df: pd.DataFrame,
    target_n: int,
    *,
    is_attack: bool,
    attack_id_caps: list[int | None],
    template_id_caps: list[int | None],
    seed: int,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Try ordered cap schedule; return (sampled_df or None, cap_record)."""
    schedule = _cap_schedule(attack_id_caps, template_id_caps, is_attack=is_attack)
    last_avail = 0
    for level_idx, (ac, tc) in enumerate(schedule):
        sampled, avail = _apply_caps_and_sample_cell(
            cell_df,
            target_n,
            is_attack=is_attack,
            attack_id_cap=ac,
            template_id_cap=tc,
            seed=_derive_seed(seed, f"lvl_{level_idx}"),
        )
        last_avail = avail
        if sampled is not None:
            return sampled, {
                "satisfied": True,
                "cap_level_index": level_idx,
                "attack_id_cap": ac,
                "template_id_cap": tc,
                "available_at_selected_cap": int(avail),
                "target_n": int(target_n),
                "realized_n": int(len(sampled)),
            }

    return None, {
        "satisfied": False,
        "cap_level_index": len(schedule),
        "attack_id_cap": None,
        "template_id_cap": None,
        "available_uncapped": int(last_avail),
        "target_n": int(target_n),
        "realized_n": 0,
    }


def _build_balanced_split(
    split_name: str,
    domains: list[str],
    benign_by_domain: dict[str, pd.DataFrame],
    attack_by_domain: dict[str, pd.DataFrame],
    *,
    target_benign: int,
    target_malicious: int,
    ratio_ben_per_mal: int,
    attack_id_caps: list[int | None],
    template_id_caps: list[int | None],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample a multi- or single-domain split following the ordered cap-relaxation hierarchy."""
    ben_quotas = _even_domain_quotas(target_benign, domains)
    mal_quotas = _even_domain_quotas(target_malicious, domains)

    sampled_parts: list[pd.DataFrame] = []
    cell_meta: dict[str, dict[str, Any]] = {}
    need_downscale = False

    for dom in domains:
        b_df, b_info = _sample_cell_with_cap_hierarchy(
            benign_by_domain[dom],
            ben_quotas[dom],
            is_attack=False,
            attack_id_caps=attack_id_caps,
            template_id_caps=template_id_caps,
            seed=_derive_seed(seed, split_name, dom, "benign"),
        )
        m_df, m_info = _sample_cell_with_cap_hierarchy(
            attack_by_domain[dom],
            mal_quotas[dom],
            is_attack=True,
            attack_id_caps=attack_id_caps,
            template_id_caps=template_id_caps,
            seed=_derive_seed(seed, split_name, dom, "malicious"),
        )
        if b_df is None or m_df is None:
            need_downscale = True
            break
        sampled_parts.extend([b_df, m_df])
        cell_meta[dom] = {"benign": b_info, "malicious": m_info}

    downscaled = False
    if need_downscale:
        downscaled = True
        min_ben_avail = min(len(benign_by_domain[d]) for d in domains)
        min_mal_avail = min(len(attack_by_domain[d]) for d in domains)
        max_mal_per_dom = min(
            min(mal_quotas.values()),
            min_mal_avail,
            min_ben_avail // int(ratio_ben_per_mal),
        )
        max_ben_per_dom = int(ratio_ben_per_mal) * max_mal_per_dom

        sampled_parts = []
        cell_meta = {}
        for dom in domains:
            b_df, b_info = _sample_cell_with_cap_hierarchy(
                benign_by_domain[dom],
                max_ben_per_dom,
                is_attack=False,
                attack_id_caps=attack_id_caps,
                template_id_caps=template_id_caps,
                seed=_derive_seed(seed, split_name, dom, "benign_downscaled"),
            )
            m_df, m_info = _sample_cell_with_cap_hierarchy(
                attack_by_domain[dom],
                max_mal_per_dom,
                is_attack=True,
                attack_id_caps=attack_id_caps,
                template_id_caps=template_id_caps,
                seed=_derive_seed(seed, split_name, dom, "malicious_downscaled"),
            )
            assert b_df is not None and m_df is not None
            b_info["downscaled_from"] = int(ben_quotas[dom])
            m_info["downscaled_from"] = int(mal_quotas[dom])
            sampled_parts.extend([b_df, m_df])
            cell_meta[dom] = {"benign": b_info, "malicious": m_info}

    combined = (
        pd.concat(sampled_parts, ignore_index=True)
        if sampled_parts
        else pd.DataFrame(columns=list(LIGHTWEIGHT_COLUMNS))
    )

    # Enrich cell metadata with realized distinct query_template_id & attack_id counts
    for dom in domains:
        dom_sub = combined.loc[combined["domain"] == dom]
        for lbl_val, lbl_name in ((0, "benign"), (1, "malicious")):
            sub = dom_sub.loc[dom_sub["label"].astype(int) == lbl_val]
            tid_unique = set(_clean_str_series(sub["query_template_id"], default="").unique())
            distinct_tids = int(len(tid_unique - {""}))
            distinct_aids = (
                int(len(set(_clean_str_series(sub["attack_id"], default="").unique()) - {""}))
                if lbl_val == 1
                else 0
            )
            cell_meta[dom][lbl_name]["realized_rows"] = int(len(sub))
            cell_meta[dom][lbl_name]["distinct_query_template_ids"] = distinct_tids
            cell_meta[dom][lbl_name]["distinct_attack_ids"] = distinct_aids

    split_meta = {
        "split_name": split_name,
        "domains": list(domains),
        "target_benign": int(target_benign),
        "target_malicious": int(target_malicious),
        "realized_benign": int((combined["label"].astype(int) == 0).sum()),
        "realized_malicious": int((combined["label"].astype(int) == 1).sum()),
        "realized_total": int(len(combined)),
        "target_ratio_ben_to_mal": int(ratio_ben_per_mal),
        "downscaled": bool(downscaled),
        "distinct_query_template_ids": int(
            len(set(_clean_str_series(combined["query_template_id"], default="").unique()) - {""})
        ),
        "distinct_attack_ids": int(
            len(
                set(
                    _clean_str_series(
                        combined.loc[combined["label"].astype(int) == 1, "attack_id"],
                        default="",
                    ).unique()
                )
                - {""}
            )
        ),
        "by_domain": cell_meta,
    }
    return combined, split_meta


def _extract_lightweight(df: pd.DataFrame, *, extra_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Select lightweight Parquet columns with uniform string/int64 dtypes."""
    out = pd.DataFrame(index=df.index)
    for col in (*LIGHTWEIGHT_COLUMNS, *extra_cols):
        if col in df.columns:
            if col == "label":
                out[col] = df[col].astype(np.int64)
            elif isinstance(df[col].dtype, pd.CategoricalDtype):
                out[col] = df[col].astype(str)
            else:
                out[col] = df[col].fillna("").astype(str)
        elif col == "label":
            out[col] = np.zeros(len(df), dtype=np.int64)
        else:
            out[col] = ""
    return out.reset_index(drop=True)


def _canonicalize_dataframe(
    df: pd.DataFrame,
    *,
    max_lex_bytes: int = 4096,
    drop_user_inputs: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract x_raw from user_inputs (if needed), run fast canonicalization, drop empties."""
    from sqli_fusion.data import preprocess as pp

    work = df.copy()
    initial_rows = int(len(work))

    if "x_raw" not in work.columns:
        if "user_inputs" not in work.columns:
            raise KeyError("Input DataFrame must contain 'user_inputs' or 'x_raw'.")
        extract_str = pp.extract_user_inputs_str
        work["x_raw"] = [extract_str(val) for val in work["user_inputs"].tolist()]
        if drop_user_inputs:
            work = work.drop(columns=["user_inputs"])
    else:
        work["x_raw"] = work["x_raw"].fillna("").astype(str)

    # Drop empty/whitespace x_raw before canonicalization
    non_empty_raw = work["x_raw"].str.strip() != ""
    dropped_empty_raw = int((~non_empty_raw).sum())
    if dropped_empty_raw > 0:
        work = work.loc[non_empty_raw].copy()

    if "x_norm" not in work.columns or "norm_hash" not in work.columns:
        if len(work) > 0:
            x_norms, norm_hashes = pp.canonicalize_norm_and_hash(
                work["x_raw"].tolist(),
                max_lex_bytes=max_lex_bytes,
            )
            work["x_norm"] = x_norms
            work["norm_hash"] = norm_hashes
        else:
            work["x_norm"] = pd.Series(dtype=str)
            work["norm_hash"] = pd.Series(dtype=str)
    else:
        work["x_norm"] = work["x_norm"].fillna("").astype(str)
        work["norm_hash"] = work["norm_hash"].fillna("").astype(str)

    non_empty_norm = work["x_norm"].str.strip() != ""
    dropped_empty_norm = int((~non_empty_norm).sum())
    if dropped_empty_norm > 0:
        work = work.loc[non_empty_norm].copy()

    stats = {
        "initial_rows": initial_rows,
        "dropped_empty_x_raw": dropped_empty_raw,
        "dropped_empty_x_norm": dropped_empty_norm,
        "retained_rows": int(len(work)),
    }
    return work, stats


def verify_gate1_invariants(
    standard_splits: dict[str, pd.DataFrame],
    domain_a_pools: dict[str, pd.DataFrame],
    tamper_manifest: dict[str, Any],
    lofo_splits: dict[str, dict[str, Any]],
    *,
    removed_admin_template_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Assert every Gate 1 zero-leakage invariant across standard and LOFO splits."""
    checks: dict[str, Any] = {}

    # 1. 0% cross-label norm_hash conflicts globally across all standard splits
    std_all = pd.concat(list(standard_splits.values()), ignore_index=True)
    std_lbl = std_all["label"].astype(int)
    std_h0 = set(std_all.loc[std_lbl == 0, "norm_hash"].dropna().unique())
    std_h1 = set(std_all.loc[std_lbl == 1, "norm_hash"].dropna().unique())
    cross_label_std = len(std_h0 & std_h1)
    assert cross_label_std == 0, f"Gate 1 FAIL: {cross_label_std} cross-label conflicts in std."
    checks["standard_cross_label_norm_hash_conflicts"] = 0

    # 2. 0% shared admin templates across all realized splits
    removed_admin = set(removed_admin_template_ids or set())
    all_check_frames: list[tuple[str, pd.DataFrame]] = list(standard_splits.items())
    for fold_name, fold_bundle in lofo_splits.items():
        for part_name in ("D_train", "D_val", "T_lofo"):
            all_check_frames.append((f"lofo_{fold_name}_{part_name}", fold_bundle[part_name]))

    for split_key, frame in all_check_frames:
        if frame.empty:
            continue
        tids = set(_clean_str_series(frame["query_template_id"], default="").unique()) - {""}
        leaked_admin = tids & removed_admin
        assert len(leaked_admin) == 0, (
            f"Gate 1 FAIL: admin templates in {split_key}: {sorted(leaked_admin)[:5]}"
        )
        name_admin = {t for t in tids if ADMIN_NAME_RE.search(t)}
        assert len(name_admin) == 0, (
            f"Gate 1 FAIL: admin-named templates in {split_key}: {sorted(name_admin)[:5]}"
        )
        if "statement_type" in frame.columns:
            stmt_admin_cnt = int(
                (frame["statement_type"].fillna("").astype(str).str.strip().str.lower() == "admin")
                .sum()
            )
            assert stmt_admin_cnt == 0, (
                f"Gate 1 FAIL: {stmt_admin_cnt} statement_type=='admin' rows in {split_key}."
            )
    checks["admin_template_leakage"] = 0

    # 3. 0% tamper_method overlap across T_train, T_val, T_test_unseen (manifest & realized)
    t_train_m = set(tamper_manifest["T_train"])
    t_val_m = set(tamper_manifest["T_val"])
    t_test_m = set(tamper_manifest["T_test_unseen"])
    assert len(t_train_m & t_val_m) == 0, "Gate 1 FAIL: manifest T_train ∩ T_val != ∅"
    assert len(t_train_m & t_test_m) == 0, "Gate 1 FAIL: manifest T_train ∩ T_test_unseen != ∅"
    assert len(t_val_m & t_test_m) == 0, "Gate 1 FAIL: manifest T_val ∩ T_test_unseen != ∅"

    def _attack_tampers(frame: pd.DataFrame) -> set[str]:
        atk = frame.loc[frame["label"].astype(int) == 1]
        if atk.empty:
            return set()
        return set(_clean_str_series(atk["tamper_method"], default="none").str.lower().unique())

    tr_tamp = _attack_tampers(standard_splits["D_train"])
    va_tamp = _attack_tampers(standard_splits["D_val"])
    te_tamp = _attack_tampers(standard_splits["T_unseen_tamper"])
    ud_tamp = _attack_tampers(standard_splits["T_unseen_domain"])
    do_tamp = _attack_tampers(standard_splits["T_double_ood"])
    assert len(tr_tamp & va_tamp) == 0, "Gate 1 FAIL: realized D_train ∩ D_val tamper overlap"
    assert len(tr_tamp & te_tamp) == 0, "Gate 1 FAIL: realized D_train ∩ T_unseen_tamper overlap"
    assert len(va_tamp & te_tamp) == 0, "Gate 1 FAIL: realized D_val ∩ T_unseen_tamper overlap"
    assert len(ud_tamp & do_tamp) == 0, "Gate 1 FAIL: T_unseen_domain ∩ T_double_ood tamper overlap"
    checks["tamper_method_3way_overlap"] = 0

    # 4. 0% 3-way attack_id overlap (B/C/D) & Domain A attack_id isolation
    def _attack_ids(frame: pd.DataFrame) -> set[str]:
        atk = frame.loc[frame["label"].astype(int) == 1]
        if atk.empty:
            return set()
        return set(_clean_str_series(atk["attack_id"], default="").unique()) - {""}

    atk_tr = _attack_ids(standard_splits["D_train"])
    atk_va = _attack_ids(standard_splits["D_val"])
    atk_te = _attack_ids(standard_splits["T_unseen_tamper"])
    assert len(atk_tr & atk_va) == 0, "Gate 1 FAIL: attack_id overlap D_train ∩ D_val"
    assert len(atk_tr & atk_te) == 0, "Gate 1 FAIL: attack_id overlap D_train ∩ T_unseen_tamper"
    assert len(atk_va & atk_te) == 0, "Gate 1 FAIL: attack_id overlap D_val ∩ T_unseen_tamper"

    atk_ud = _attack_ids(standard_splits["T_unseen_domain"])
    atk_do = _attack_ids(standard_splits["T_double_ood"])
    assert len(atk_ud & atk_do) == 0, (
        "Gate 1 FAIL: attack_id overlap T_unseen_domain ∩ T_double_ood"
    )
    checks["attack_id_3way_overlap"] = 0

    # 5. 0% 3-way query_template_id overlap (B/C/D) & Domain A strictly excluded from B/C/D splits
    def _template_ids(frame: pd.DataFrame) -> set[str]:
        if frame.empty:
            return set()
        return set(_clean_str_series(frame["query_template_id"], default="").unique()) - {""}

    tid_tr = _template_ids(standard_splits["D_train"])
    tid_va = _template_ids(standard_splits["D_val"])
    tid_te = _template_ids(standard_splits["T_unseen_tamper"])
    assert len(tid_tr & tid_va) == 0, "Gate 1 FAIL: query_template_id overlap D_train ∩ D_val"
    assert len(tid_tr & tid_te) == 0, "Gate 1 FAIL: template overlap D_train ∩ T_unseen_tamper"
    assert len(tid_va & tid_te) == 0, "Gate 1 FAIL: template overlap D_val ∩ T_unseen_tamper"

    for src_split in ("D_train", "D_val", "T_unseen_tamper"):
        doms = set(standard_splits[src_split]["domain"].astype(str).unique())
        assert HELD_OUT_DOMAIN not in doms, f"Gate 1 FAIL: Domain A leaked into {src_split}!"
    checks["query_template_id_3way_overlap"] = 0
    checks["domain_a_in_source_splits"] = 0

    # 6. 0% D_train ∩ D_val norm_hash overlap
    train_hashes = set(standard_splits["D_train"]["norm_hash"].dropna().unique())
    val_hashes = set(standard_splits["D_val"]["norm_hash"].dropna().unique())
    assert len(train_hashes & val_hashes) == 0, "Gate 1 FAIL: D_train ∩ D_val norm_hash overlap"
    checks["d_train_d_val_norm_hash_overlap"] = 0

    # 7. 0% A_ben_1 / A_ben_2 / A_ben_3 template AND norm_hash overlap
    pool_names = ("A_ben_1", "A_ben_2", "A_ben_3")
    pool_tids = {p: _template_ids(domain_a_pools[p]) for p in pool_names}
    pool_hashes = {
        p: set(domain_a_pools[p]["norm_hash"].dropna().unique()) for p in pool_names
    }
    for i, p1 in enumerate(pool_names):
        for p2 in pool_names[i + 1 :]:
            assert len(pool_tids[p1] & pool_tids[p2]) == 0, (
                f"Gate 1 FAIL: Domain A template overlap {p1} ∩ {p2}"
            )
            assert len(pool_hashes[p1] & pool_hashes[p2]) == 0, (
                f"Gate 1 FAIL: Domain A norm_hash overlap {p1} ∩ {p2}"
            )
    checks["domain_a_pool_template_overlap"] = 0
    checks["domain_a_pool_norm_hash_overlap"] = 0

    # 8. LOFO fold invariants
    lofo_checks: dict[str, dict[str, int]] = {}
    for fold_name, bundle in lofo_splits.items():
        held_family = str(bundle["held_out_family"])
        held_tampers = {str(t).strip().lower() for t in bundle["held_out_tampers"]}
        f_train = bundle["D_train"]
        f_val = bundle["D_val"]
        f_test = bundle["T_lofo"]

        # Zero cross-label conflicts within fold
        f_all = pd.concat([f_train, f_val, f_test], ignore_index=True)
        fl = f_all["label"].astype(int)
        assert (
            len(
                set(f_all.loc[fl == 0, "norm_hash"].dropna().unique())
                & set(f_all.loc[fl == 1, "norm_hash"].dropna().unique())
            )
            == 0
        ), f"Gate 1 FAIL: cross-label norm_hash conflict in LOFO {fold_name}"

        # Zero held-out family tampers in D_train_f and D_val_f
        ft_tamp = _attack_tampers(f_train)
        fv_tamp = _attack_tampers(f_val)
        assert len(ft_tamp & held_tampers) == 0, (
            f"Gate 1 FAIL: held-out {held_family} tampers in LOFO {fold_name} D_train"
        )
        assert len(fv_tamp & held_tampers) == 0, (
            f"Gate 1 FAIL: held-out {held_family} tampers in LOFO {fold_name} D_val"
        )
        if not f_train.empty:
            f_tr_atk_fam = set(
                f_train.loc[f_train["label"].astype(int) == 1, "tamper_family"].astype(str)
            )
            assert held_family not in f_tr_atk_fam, (
                f"Gate 1 FAIL: held-out family {held_family} in LOFO {fold_name} D_train"
            )
        if not f_val.empty:
            f_va_atk_fam = set(
                f_val.loc[f_val["label"].astype(int) == 1, "tamper_family"].astype(str)
            )
            assert held_family not in f_va_atk_fam, (
                f"Gate 1 FAIL: held-out family {held_family} in LOFO {fold_name} D_val"
            )

        # T_lofo_f malicious rows strictly from held-out family & Domain A
        ftest_atk = f_test.loc[f_test["label"].astype(int) == 1]
        if not ftest_atk.empty:
            assert set(ftest_atk["domain"].astype(str).unique()) == {HELD_OUT_DOMAIN}, (
                f"Gate 1 FAIL: non-Domain-A attacks in LOFO {fold_name} T_lofo"
            )
            assert set(ftest_atk["tamper_family"].astype(str).unique()) == {held_family}, (
                f"Gate 1 FAIL: non-{held_family} attacks in LOFO {fold_name} T_lofo"
            )
        ftest_ben = f_test.loc[f_test["label"].astype(int) == 0]
        if not ftest_ben.empty:
            assert set(ftest_ben["domain"].astype(str).unique()) == {HELD_OUT_DOMAIN}, (
                f"Gate 1 FAIL: non-Domain-A benign in LOFO {fold_name} T_lofo"
            )
            assert _template_ids(ftest_ben).issubset(pool_tids["A_ben_2"]), (
                f"Gate 1 FAIL: T_lofo benign outside A_ben_2 in LOFO {fold_name}"
            )

        # Disjoint attack_ids, templates, and norm_hashes between D_train_f and D_val_f
        assert len(_attack_ids(f_train) & _attack_ids(f_val)) == 0, (
            f"Gate 1 FAIL: attack_id overlap in LOFO {fold_name} D_train ∩ D_val"
        )
        assert len(_template_ids(f_train) & _template_ids(f_val)) == 0, (
            f"Gate 1 FAIL: template overlap in LOFO {fold_name} D_train ∩ D_val"
        )
        assert (
            len(
                set(f_train["norm_hash"].dropna().unique())
                & set(f_val["norm_hash"].dropna().unique())
            )
            == 0
        ), f"Gate 1 FAIL: norm_hash overlap in LOFO {fold_name} D_train ∩ D_val"

        # Domain A strictly excluded from D_train_f and D_val_f
        assert HELD_OUT_DOMAIN not in set(f_train["domain"].astype(str).unique())
        assert HELD_OUT_DOMAIN not in set(f_val["domain"].astype(str).unique())

        lofo_checks[fold_name] = {
            "held_out_family_in_train_or_val": 0,
            "train_val_attack_id_overlap": 0,
            "train_val_template_overlap": 0,
            "train_val_norm_hash_overlap": 0,
        }
    checks["lofo_folds"] = lofo_checks

    # 9. Hard negatives check (if present)
    if "T_hard_neg" in standard_splits and not standard_splits["T_hard_neg"].empty:
        hn = standard_splits["T_hard_neg"]
        assert int((hn["label"].astype(int) != 0).sum()) == 0, (
            "Gate 1 FAIL: non-zero label in T_hard_neg!"
        )
        hn_hashes = set(hn["norm_hash"].dropna().unique())
        assert len(hn_hashes & train_hashes) == 0, (
            "Gate 1 FAIL: T_hard_neg overlaps D_train norm_hash!"
        )
        assert len(hn_hashes & val_hashes) == 0, (
            "Gate 1 FAIL: T_hard_neg overlaps D_val norm_hash!"
        )
        checks["hard_neg_train_val_norm_hash_overlap"] = 0

    return {"passed": True, "checks": checks}


def _prepare_hard_negatives(
    cfg: ProjectConfig,
    *,
    a_ben_3: pd.DataFrame,
    exclude_hashes: set[str],
    seed: int,
    skip_hard_negatives: bool,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Build T_hard_neg (H1 XSS + H2 HTTP + H3 English from A_ben_3 + AG News)."""
    if skip_hard_negatives:
        return None, {
            "status": "skipped",
            "reason": "--skip-hard-negatives flag set",
            "a_ben_3_available_rows": int(len(a_ben_3)),
            "total_rows": 0,
        }

    from sqli_fusion.data import ingest as ing

    max_lex_bytes = int(cfg.features.get("l_max_lex_bytes", 4096))
    h3_target = int(cfg.data["splits"]["T_hard_neg"]["H3_english"])

    # Filter A_ben_3 against exclude_hashes BEFORE sampling so H3 rows have 0% overlap
    if not a_ben_3.empty and "norm_hash" in a_ben_3.columns:
        a_ben_3_clean = a_ben_3.loc[~a_ben_3["norm_hash"].isin(exclude_hashes)].copy()
    else:
        a_ben_3_clean = a_ben_3.copy()

    if not a_ben_3_clean.empty and "user_inputs" not in a_ben_3_clean.columns:
        a_ben_3_clean["user_inputs"] = a_ben_3_clean["x_raw"].astype(str)

    # Oversample from external loaders so post-canonicalization norm_hash dedup still
    # yields exact target_per_stratum rows (1,000 H1 + 500 CSIC + 500 HTTPParams + 1,000 H3).
    try:
        hn_df, extra_audit = ing.load_hard_negatives(
            cfg.paths.raw_data_dir,
            domain_a_ben_3_df=a_ben_3_clean,
            seed=seed,
            target_per_stratum=h3_target * 4,
        )
    except FileNotFoundError as exc:
        return None, {
            "status": "missing_external_files",
            "error": str(exc),
            "a_ben_3_available_rows": int(len(a_ben_3_clean)),
            "total_rows": 0,
        }

    if hn_df is None or not isinstance(hn_df, pd.DataFrame) or hn_df.empty:
        return None, {
            "status": str(extra_audit.get("status", "missing_all")),
            "details": extra_audit,
            "a_ben_3_available_rows": int(len(a_ben_3_clean)),
            "total_rows": 0,
        }

    hn_work = hn_df.copy()
    hn_work["label"] = 0
    if "domain" not in hn_work.columns:
        hn_work["domain"] = hn_work["stratum"] if "stratum" in hn_work.columns else "T_hard_neg"
    if "stratum" not in hn_work.columns:
        hn_work["stratum"] = hn_work["domain"].astype(str)
    if "source" not in hn_work.columns:
        hn_work["source"] = hn_work["stratum"].astype(str)

    hn_work, canon_stats = _canonicalize_dataframe(
        hn_work,
        max_lex_bytes=max_lex_bytes,
        drop_user_inputs=True,
    )
    hn_work = hn_work.loc[~hn_work["norm_hash"].isin(exclude_hashes)].copy()
    hn_work = hn_work.drop_duplicates(subset=["norm_hash"], keep="first")

    # Deterministically trim each stratum/source down to exact v3.1 target quotas
    h1_target = int(cfg.data["splits"]["T_hard_neg"]["H1_xss"])
    h2_target = int(cfg.data["splits"]["T_hard_neg"]["H2_http"])
    h2_csic_target = h2_target // 2
    h2_hp_target = h2_target - h2_csic_target

    def _cap_subset(sub: pd.DataFrame, limit: int, tag: str) -> pd.DataFrame:
        if len(sub) <= limit:
            return sub
        ordered = sub.sort_values("norm_hash", kind="mergesort")
        local_rng = np.random.default_rng(_derive_seed(seed, "hn_cap", tag))
        pick = np.sort(local_rng.permutation(len(ordered))[:limit])
        return ordered.iloc[pick].copy()

    trimmed_parts: list[pd.DataFrame] = []
    h1_sub = _cap_subset(
        hn_work.loc[hn_work["stratum"].astype(str) == "H1_xss"], h1_target, "H1_xss"
    )
    if not h1_sub.empty:
        trimmed_parts.append(h1_sub)

    h2_all = hn_work.loc[hn_work["stratum"].astype(str) == "H2_http"]
    h2_csic = _cap_subset(
        h2_all.loc[h2_all["source"].astype(str).str.contains("csic", case=False, na=False)],
        h2_csic_target,
        "H2_csic",
    )
    h2_hp = _cap_subset(
        h2_all.loc[h2_all["source"].astype(str).str.contains("httpparams", case=False, na=False)],
        h2_hp_target,
        "H2_hp",
    )
    h2_other = h2_all.loc[
        ~h2_all["source"].astype(str).str.contains("csic|httpparams", case=False, na=False)
    ]
    h2_parts = [p for p in (h2_csic, h2_hp, h2_other) if not p.empty]
    if h2_parts:
        h2_combined = _cap_subset(pd.concat(h2_parts, ignore_index=True), h2_target, "H2_http")
        trimmed_parts.append(h2_combined)

    h3_all = hn_work.loc[hn_work["stratum"].astype(str) == "H3_english"]
    h3_a3 = _cap_subset(
        h3_all.loc[h3_all["source"].astype(str) == "A_ben_3"], h3_target, "H3_a3"
    )
    h3_need = max(0, h3_target - len(h3_a3))
    h3_ag = _cap_subset(
        h3_all.loc[h3_all["source"].astype(str) != "A_ben_3"], h3_need, "H3_ag"
    )
    h3_parts = [p for p in (h3_a3, h3_ag) if not p.empty]
    if h3_parts:
        trimmed_parts.append(pd.concat(h3_parts, ignore_index=True))

    hn_work = (
        pd.concat(trimmed_parts, ignore_index=True)
        if trimmed_parts
        else hn_work.iloc[0:0].copy()
    )

    # Supplement H3_english with remaining SQL-adjacent A_ben_3 rows if dedup reduced count
    h3_existing = hn_work.loc[hn_work["stratum"].astype(str) == "H3_english"]
    used_hashes = exclude_hashes | set(hn_work["norm_hash"].unique())

    if len(h3_existing) < h3_target and not a_ben_3_clean.empty:
        a3_cand = a_ben_3_clean.loc[~a_ben_3_clean["norm_hash"].isin(used_hashes)].copy()
        sql_adj = a3_cand["x_norm"].astype(str).str.contains(
            _H3_SQL_HOMONYM_RE, regex=True, na=False
        )
        a3_cand = a3_cand.loc[sql_adj].copy()
        need = h3_target - len(h3_existing)
        if not a3_cand.empty:
            a3_cand = a3_cand.sort_values("norm_hash", kind="mergesort")
            rng = np.random.default_rng(_derive_seed(seed, "h3_a_ben_3"))
            take = min(need, len(a3_cand))
            a3_sel = a3_cand.iloc[np.sort(rng.permutation(len(a3_cand))[:take])].copy()
            a3_sel["stratum"] = "H3_english"
            a3_sel["source"] = "A_ben_3"
            hn_work = pd.concat([hn_work, a3_sel], ignore_index=True)
            hn_work = hn_work.drop_duplicates(subset=["norm_hash"], keep="first")

    hn_out = _extract_lightweight(hn_work, extra_cols=("stratum", "source"))
    by_stratum = {
        str(k): int(v) for k, v in hn_out["stratum"].value_counts().sort_index().items()
    }
    is_complete = (
        by_stratum.get("H1_xss", 0) >= h1_target
        and by_stratum.get("H2_http", 0) >= h2_target
        and by_stratum.get("H3_english", 0) >= h3_target
    )
    loader_status = "complete" if is_complete else str(extra_audit.get("status", "loaded"))
    status = {
        "status": loader_status,
        "total_rows": int(len(hn_out)),
        "by_stratum": by_stratum,
        "canonicalization": canon_stats,
        "loader_details": extra_audit,
    }
    return hn_out, status


def build_standard_and_lofo_splits(
    cfg: ProjectConfig,
    *,
    seed: int | None = None,
    download: bool = False,
    skip_hard_negatives: bool = False,
) -> dict[str, Any]:
    """Build frozen standard OOD splits, LOFO folds, and atomic manifests with Gate 1 checks."""
    validate_config(cfg)
    split_seed = int(cfg.data.get("split_seed", 42) if seed is None else seed)
    cfg_hash = compute_config_hash(cfg)

    from sqli_fusion.data import ingest as ing

    raw_dir = cfg.paths.raw_data_dir
    processed_dir = cfg.paths.processed_data_dir
    manifests_dir = cfg.paths.manifests_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # 0. Optional download + external version pinning
    if download:
        ing.download_superviz26(raw_dir)
        ing.download_nitvob_assets(raw_dir)
        if not skip_hard_negatives:
            ing.download_hard_negatives(raw_dir)

    versions_info = ing.pin_external_versions(manifests_dir, cfg, raw_dir=raw_dir)
    if not isinstance(versions_info, dict):
        versions_info = {"result": str(versions_info)}
    versions_payload = {
        "spec_version": SPEC_VERSION,
        "config_hash": cfg_hash,
        "created_at": utc_now_iso(),
        **versions_info,
    }
    atomic_write_json(manifests_dir / "versions.json", versions_payload)

    # 1. Load Superviz26-SQL strictly from split="test" with full ingest insider filtering
    exclude_insider = bool(cfg.data.get("exclude_insider_rows", True))
    raw_df, ingest_audit = ing.load_superviz26_test_split(
        raw_dir,
        exclude_insider=exclude_insider,
    )
    if exclude_insider and len(raw_df) > 0:
        rem_insider_mask, _ = ing.audit_insider_rows(raw_df)
        assert int(rem_insider_mask.sum()) == 0, (
            f"Insider rows remained after ingestion exclusion: {int(rem_insider_mask.sum())}"
        )

    raw_count_before_insider = int(ingest_audit["rows_before_insider_filter"])
    insider_excluded_count = int(ingest_audit["rows_excluded_insider"])
    insider_audit = dict(ingest_audit)

    # 2. Standardize core metadata columns cleanly as compact sorted Categoricals
    raw_df["label"] = raw_df["label"].astype(np.int8)
    raw_df["domain"] = _clean_categorical_series(raw_df["domain"], default="")
    raw_df["query_template_id"] = _clean_categorical_series(
        raw_df["query_template_id"], default=""
    )
    opt_cols = (
        "attack_id",
        "attack_technique",
        "attack_stage",
        "attack_status",
        "statement_type",
    )
    for opt_col in opt_cols:
        if opt_col in raw_df.columns:
            raw_df[opt_col] = _clean_categorical_series(raw_df[opt_col], default="")
        else:
            raw_df[opt_col] = pd.Categorical([""] * len(raw_df))
    if "tamper_method" in raw_df.columns:
        raw_df["tamper_method"] = _clean_categorical_series(
            raw_df["tamper_method"], default="none", lowercase=True
        )
    else:
        raw_df["tamper_method"] = pd.Categorical(["none"] * len(raw_df), categories=["none"])
    raw_df.loc[raw_df["label"] == 0, "tamper_method"] = "none"

    # 3. Global exclusion of shared/administrative templates BEFORE empty-x_raw drop
    #    so all 56 admin templates (36,830 rows) are explicitly accounted for in data_audit.json.
    expected_shared = int(cfg.data.get("expected_shared_admin_templates", 14))
    raw_df, admin_audit = exclude_shared_admin_templates(raw_df, expected_shared=expected_shared)
    removed_admin_ids = set(admin_audit["removed_template_ids"])

    # 4. Fast canonicalization (x_raw -> x_norm, norm_hash) and remaining empty-row drop
    max_lex_bytes = int(cfg.features.get("l_max_lex_bytes", 4096))
    df, canon_stats = _canonicalize_dataframe(
        raw_df,
        max_lex_bytes=max_lex_bytes,
        drop_user_inputs=True,
    )
    del raw_df
    gc.collect()

    # 5. Cross-label norm_hash conflict purge
    df, conflict_audit = purge_cross_label_conflicts(df)

    # 5. Export suspicious short non-metacharacter attack audit CSV
    suspicious_audit = export_suspicious_attack_audit(
        df,
        manifests_dir / "suspicious_attack_audit.csv",
        n=int(cfg.data.get("manual_short_attack_audit_size", 200)),
        max_len=int(cfg.data.get("manual_audit_max_len", 25)),
        seed=split_seed,
    )

    # 6. Empirical trivial-tamper audit
    tamper_audit = audit_trivial_tampers(
        df,
        threshold=float(cfg.data.get("trivial_tamper_erasure_threshold", 0.80)),
    )
    atomic_write_json(
        manifests_dir / "tamper_audit.json",
        {
            "spec_version": SPEC_VERSION,
            "config_hash": cfg_hash,
            "created_at": utc_now_iso(),
            **tamper_audit,
        },
    )

    # 7. Family-stratified tamper split & tamper_family column assignment
    observed_attack_tampers = set(
        df.loc[df["label"] == 1, "tamper_method"].dropna().astype(str).unique()
    )
    tamper_manifest = _split_tampers_by_family(
        observed_attack_tampers,
        cfg.data["tamper_families"],
        seed=split_seed,
    )
    tamper_to_family = tamper_manifest["tamper_to_family"]
    if isinstance(df["tamper_method"].dtype, pd.CategoricalDtype):
        tm_cats = df["tamper_method"].cat.categories
        fam_for_cat = [tamper_to_family.get(str(t), "F_unmapped") for t in tm_cats]
        unique_fams = sorted(set(fam_for_cat) | {"F_unmapped"})
        fam_to_code = {f: i for i, f in enumerate(unique_fams)}
        remap_fam = np.array([fam_to_code[f] for f in fam_for_cat], dtype=np.int32)
        tm_codes = df["tamper_method"].cat.codes.to_numpy()
        fam_codes = np.full(len(tm_codes), fam_to_code["F_unmapped"], dtype=np.int32)
        valid_tm = tm_codes >= 0
        if np.any(valid_tm):
            fam_codes[valid_tm] = remap_fam[tm_codes[valid_tm]]
        df["tamper_family"] = pd.Categorical.from_codes(fam_codes, categories=unique_fams)
    else:
        df["tamper_family"] = (
            df["tamper_method"].astype(str).map(lambda t: tamper_to_family.get(t, "F_unmapped"))
        )
    atomic_write_json(
        manifests_dir / "tamper_manifest.json",
        {
            "spec_version": SPEC_VERSION,
            "config_hash": cfg_hash,
            "created_at": utc_now_iso(),
            **tamper_manifest,
        },
    )

    # 8. Deduplicate norm_hash within each (domain, query_template_id) group deterministically
    rows_before_dedup = int(len(df))
    dup_mask = df.duplicated(subset=["domain", "query_template_id", "norm_hash"], keep=False)
    if dup_mask.any():
        unique_part = df.loc[~dup_mask]
        dup_part = (
            df.loc[dup_mask]
            .sort_values(
                ["domain", "query_template_id", "norm_hash", "attack_id", "tamper_method"],
                kind="mergesort",
            )
            .drop_duplicates(subset=["domain", "query_template_id", "norm_hash"], keep="first")
        )
        df = pd.concat([unique_part, dup_part], ignore_index=True)
        del unique_part, dup_part
        gc.collect()
    rows_after_dedup = int(len(df))

    # 9. Template allocations for B/C/D and Domain A benign pools
    source_template_splits: dict[str, dict[str, list[str]]] = {}
    template_alloc_meta: dict[str, Any] = {}
    q_train_set: set[str] = set()
    q_val_set: set[str] = set()
    q_test_set: set[str] = set()

    for dom in SOURCE_DOMAINS:
        dom_cfg = cfg.data["domains"][dom]
        dom_tids = (
            set(df.loc[df["domain"] == dom, "query_template_id"].unique()) - {""}
        )
        parts, meta = _allocate_templates_exact(
            dom_tids,
            {
                "train": int(dom_cfg["train"]),
                "val": int(dom_cfg["val"]),
                "test": int(dom_cfg["test"]),
            },
            seed=_derive_seed(split_seed, "templates", dom),
        )
        source_template_splits[dom] = parts
        template_alloc_meta[dom] = meta
        q_train_set.update(parts["train"])
        q_val_set.update(parts["val"])
        q_test_set.update(parts["test"])

    # Domain A benign pools (0% template AND 0% norm_hash overlap across A_ben_1/2/3)
    dom_a_df = df.loc[df["domain"] == HELD_OUT_DOMAIN]
    dom_a_ben = dom_a_df.loc[dom_a_df["label"] == 0]
    dom_a_atk = dom_a_df.loc[dom_a_df["label"] == 1]
    dom_a_ben_tids = set(dom_a_ben["query_template_id"].unique()) - {""}
    a_pool_cfg = cfg.data["domains"][HELD_OUT_DOMAIN]["ben_pools"]
    a_pool_tids, a_pool_meta = _allocate_templates_exact(
        dom_a_ben_tids,
        {
            "A_ben_1": int(a_pool_cfg["A_ben_1"]),
            "A_ben_2": int(a_pool_cfg["A_ben_2"]),
            "A_ben_3": int(a_pool_cfg["A_ben_3"]),
        },
        seed=_derive_seed(split_seed, "templates", HELD_OUT_DOMAIN),
    )
    template_alloc_meta[HELD_OUT_DOMAIN] = a_pool_meta

    domain_a_pools: dict[str, pd.DataFrame] = {}
    domain_a_pool_dedup_dropped: dict[str, int] = {}
    seen_a_hashes: set[str] = set()
    for pool_name in ("A_ben_1", "A_ben_2", "A_ben_3"):
        pool_raw = dom_a_ben.loc[dom_a_ben["query_template_id"].isin(a_pool_tids[pool_name])]
        dup_mask = pool_raw["norm_hash"].isin(seen_a_hashes)
        domain_a_pool_dedup_dropped[pool_name] = int(dup_mask.sum())
        pool_clean = pool_raw.loc[~dup_mask].copy()
        seen_a_hashes.update(pool_clean["norm_hash"].unique())
        domain_a_pools[pool_name] = pool_clean

    # 10. 3-way attack_id isolation for source domains B/C/D BEFORE split filtering
    t_train_set = set(tamper_manifest["T_train"])
    t_val_set = set(tamper_manifest["T_val"])
    t_test_set = set(tamper_manifest["T_test_unseen"])

    src_df = df.loc[df["domain"].isin(SOURCE_DOMAINS)]
    src_ben = src_df.loc[src_df["label"] == 0]
    src_atk = src_df.loc[src_df["label"] == 1]

    src_atk_buckets = _partition_attack_ids(
        src_atk,
        {
            "val": src_atk["query_template_id"].isin(q_val_set)
            & src_atk["tamper_method"].isin(t_val_set),
            "test": src_atk["query_template_id"].isin(q_test_set)
            & src_atk["tamper_method"].isin(t_test_set),
            "train": src_atk["query_template_id"].isin(q_train_set)
            & src_atk["tamper_method"].isin(t_train_set),
        },
        priority_order=("val", "test", "train"),
    )

    # Also isolate Domain A attack_ids between T_unseen_domain and T_double_ood
    dom_a_atk_buckets = _partition_attack_ids(
        dom_a_atk,
        {
            "T_double_ood": dom_a_atk["tamper_method"].isin(t_test_set),
            "T_unseen_domain": dom_a_atk["tamper_method"].isin(t_train_set),
        },
        priority_order=("T_double_ood", "T_unseen_domain"),
    )

    attack_id_caps = list(cfg.data["caps"]["attack_id_caps"])
    template_id_caps = list(cfg.data["caps"]["template_id_caps"])
    splits_cfg = cfg.data["splits"]

    # 11. Build standard OOD splits with ordered cap-relaxation hierarchy
    # 11a. D_train
    d_train_ben = {
        d: src_ben.loc[
            (src_ben["domain"] == d)
            & (src_ben["query_template_id"].isin(source_template_splits[d]["train"]))
        ]
        for d in SOURCE_DOMAINS
    }
    d_train_atk = {
        d: src_atk.loc[
            (src_atk["domain"] == d)
            & (src_atk["query_template_id"].isin(source_template_splits[d]["train"]))
            & (src_atk["tamper_method"].isin(t_train_set))
            & (
                (src_atk["attack_id"] == "")
                | (src_atk["attack_id"].isin(src_atk_buckets["train"]))
            )
        ]
        for d in SOURCE_DOMAINS
    }
    d_train_df, d_train_meta = _build_balanced_split(
        "D_train",
        list(SOURCE_DOMAINS),
        d_train_ben,
        d_train_atk,
        target_benign=int(splits_cfg["D_train"]["benign"]),
        target_malicious=int(splits_cfg["D_train"]["malicious"]),
        ratio_ben_per_mal=2,
        attack_id_caps=attack_id_caps,
        template_id_caps=template_id_caps,
        seed=split_seed,
    )
    train_norm_hashes = set(d_train_df["norm_hash"].dropna().unique())

    # 11b. D_val (enforce 0% norm_hash overlap with D_train BEFORE subsampling)
    d_val_ben = {
        d: src_ben.loc[
            (src_ben["domain"] == d)
            & (src_ben["query_template_id"].isin(source_template_splits[d]["val"]))
            & (~src_ben["norm_hash"].isin(train_norm_hashes))
        ]
        for d in SOURCE_DOMAINS
    }
    d_val_atk = {
        d: src_atk.loc[
            (src_atk["domain"] == d)
            & (src_atk["query_template_id"].isin(source_template_splits[d]["val"]))
            & (src_atk["tamper_method"].isin(t_val_set))
            & ((src_atk["attack_id"] == "") | (src_atk["attack_id"].isin(src_atk_buckets["val"])))
            & (~src_atk["norm_hash"].isin(train_norm_hashes))
        ]
        for d in SOURCE_DOMAINS
    }
    d_val_df, d_val_meta = _build_balanced_split(
        "D_val",
        list(SOURCE_DOMAINS),
        d_val_ben,
        d_val_atk,
        target_benign=int(splits_cfg["D_val"]["benign"]),
        target_malicious=int(splits_cfg["D_val"]["malicious"]),
        ratio_ben_per_mal=9,
        attack_id_caps=attack_id_caps,
        template_id_caps=template_id_caps,
        seed=split_seed,
    )
    val_norm_hashes = set(d_val_df["norm_hash"].dropna().unique())

    # 11c. T_unseen_tamper (in-domain B/C/D, Q_test, T_test_unseen)
    t_ut_ben = {
        d: src_ben.loc[
            (src_ben["domain"] == d)
            & (src_ben["query_template_id"].isin(source_template_splits[d]["test"]))
        ]
        for d in SOURCE_DOMAINS
    }
    t_ut_atk = {
        d: src_atk.loc[
            (src_atk["domain"] == d)
            & (src_atk["query_template_id"].isin(source_template_splits[d]["test"]))
            & (src_atk["tamper_method"].isin(t_test_set))
            & (
                (src_atk["attack_id"] == "")
                | (src_atk["attack_id"].isin(src_atk_buckets["test"]))
            )
        ]
        for d in SOURCE_DOMAINS
    }
    t_ut_df, t_ut_meta = _build_balanced_split(
        "T_unseen_tamper",
        list(SOURCE_DOMAINS),
        t_ut_ben,
        t_ut_atk,
        target_benign=int(splits_cfg["T_unseen_tamper"]["benign"]),
        target_malicious=int(splits_cfg["T_unseen_tamper"]["malicious"]),
        ratio_ben_per_mal=9,
        attack_id_caps=attack_id_caps,
        template_id_caps=template_id_caps,
        seed=split_seed,
    )

    # 11d. T_unseen_domain (Domain A, A_ben_1, T_train tampers)
    t_ud_atk = dom_a_atk.loc[
        dom_a_atk["tamper_method"].isin(t_train_set)
        & (
            (dom_a_atk["attack_id"] == "")
            | (dom_a_atk["attack_id"].isin(dom_a_atk_buckets["T_unseen_domain"]))
        )
    ]
    t_ud_df, t_ud_meta = _build_balanced_split(
        "T_unseen_domain",
        [HELD_OUT_DOMAIN],
        {HELD_OUT_DOMAIN: domain_a_pools["A_ben_1"]},
        {HELD_OUT_DOMAIN: t_ud_atk},
        target_benign=int(splits_cfg["T_unseen_domain"]["benign"]),
        target_malicious=int(splits_cfg["T_unseen_domain"]["malicious"]),
        ratio_ben_per_mal=9,
        attack_id_caps=attack_id_caps,
        template_id_caps=template_id_caps,
        seed=split_seed,
    )

    # 11e. T_double_ood (Domain A, A_ben_2, T_test_unseen tampers)
    t_do_atk = dom_a_atk.loc[
        dom_a_atk["tamper_method"].isin(t_test_set)
        & (
            (dom_a_atk["attack_id"] == "")
            | (dom_a_atk["attack_id"].isin(dom_a_atk_buckets["T_double_ood"]))
        )
    ]
    t_do_df, t_do_meta = _build_balanced_split(
        "T_double_ood",
        [HELD_OUT_DOMAIN],
        {HELD_OUT_DOMAIN: domain_a_pools["A_ben_2"]},
        {HELD_OUT_DOMAIN: t_do_atk},
        target_benign=int(splits_cfg["T_double_ood"]["benign"]),
        target_malicious=int(splits_cfg["T_double_ood"]["malicious"]),
        ratio_ben_per_mal=9,
        attack_id_caps=attack_id_caps,
        template_id_caps=template_id_caps,
        seed=split_seed,
    )

    standard_splits: dict[str, pd.DataFrame] = {
        "D_train": _extract_lightweight(d_train_df),
        "D_val": _extract_lightweight(d_val_df),
        "T_unseen_tamper": _extract_lightweight(t_ut_df),
        "T_unseen_domain": _extract_lightweight(t_ud_df),
        "T_double_ood": _extract_lightweight(t_do_df),
    }
    standard_metas: dict[str, dict[str, Any]] = {
        "D_train": d_train_meta,
        "D_val": d_val_meta,
        "T_unseen_tamper": t_ut_meta,
        "T_unseen_domain": t_ud_meta,
        "T_double_ood": t_do_meta,
    }

    # 11f. Optional T_hard_neg (H1/H2/H3)
    hn_df, hard_neg_status = _prepare_hard_negatives(
        cfg,
        a_ben_3=domain_a_pools["A_ben_3"],
        exclude_hashes=(
            train_norm_hashes
            | val_norm_hashes
            | set(domain_a_pools["A_ben_1"]["norm_hash"].dropna().unique())
            | set(domain_a_pools["A_ben_2"]["norm_hash"].dropna().unique())
        ),
        seed=split_seed,
        skip_hard_negatives=skip_hard_negatives,
    )
    if hn_df is not None and not hn_df.empty:
        standard_splits["T_hard_neg"] = hn_df

    # 12. Build LOFO folds (F1..F4)
    lofo_cfg = cfg.data["lofo"]
    fast_folds: list[str] = [str(f) for f in lofo_cfg["fast_folds"]]
    fold_to_family: dict[str, str] = {
        str(k): str(v) for k, v in lofo_cfg["fold_to_family"].items()
    }
    lofo_splits_runtime: dict[str, dict[str, Any]] = {}
    lofo_manifest_folds: dict[str, dict[str, Any]] = {}

    for fold in fast_folds:
        held_family = fold_to_family[fold]
        held_tampers = sorted(
            str(t).strip().lower() for t in cfg.data["tamper_families"][held_family]
        )
        held_tamper_set = set(held_tampers)
        allowed_src_atk = src_atk.loc[
            (~src_atk["tamper_method"].isin(held_tamper_set))
            & (src_atk["tamper_family"] != held_family)
        ]

        # Partition source attack_ids disjointly between D_train_f and D_val_f
        fold_atk_buckets = _partition_attack_ids(
            allowed_src_atk,
            {
                "val": allowed_src_atk["query_template_id"].isin(q_val_set),
                "train": allowed_src_atk["query_template_id"].isin(q_train_set),
            },
            priority_order=("val", "train"),
        )

        f_tr_ben = {
            d: src_ben.loc[
                (src_ben["domain"] == d)
                & (src_ben["query_template_id"].isin(source_template_splits[d]["train"]))
            ]
            for d in SOURCE_DOMAINS
        }
        f_tr_atk = {
            d: allowed_src_atk.loc[
                (allowed_src_atk["domain"] == d)
                & (allowed_src_atk["query_template_id"].isin(source_template_splits[d]["train"]))
                & (
                    (allowed_src_atk["attack_id"] == "")
                    | (allowed_src_atk["attack_id"].isin(fold_atk_buckets["train"]))
                )
            ]
            for d in SOURCE_DOMAINS
        }
        f_tr_df, f_tr_meta = _build_balanced_split(
            f"lofo_{fold}_D_train",
            list(SOURCE_DOMAINS),
            f_tr_ben,
            f_tr_atk,
            target_benign=int(splits_cfg["D_train"]["benign"]),
            target_malicious=int(splits_cfg["D_train"]["malicious"]),
            ratio_ben_per_mal=2,
            attack_id_caps=attack_id_caps,
            template_id_caps=template_id_caps,
            seed=_derive_seed(split_seed, "lofo", fold),
        )
        f_tr_hashes = set(f_tr_df["norm_hash"].dropna().unique())

        f_va_ben = {
            d: src_ben.loc[
                (src_ben["domain"] == d)
                & (src_ben["query_template_id"].isin(source_template_splits[d]["val"]))
                & (~src_ben["norm_hash"].isin(f_tr_hashes))
            ]
            for d in SOURCE_DOMAINS
        }
        f_va_atk = {
            d: allowed_src_atk.loc[
                (allowed_src_atk["domain"] == d)
                & (allowed_src_atk["query_template_id"].isin(source_template_splits[d]["val"]))
                & (
                    (allowed_src_atk["attack_id"] == "")
                    | (allowed_src_atk["attack_id"].isin(fold_atk_buckets["val"]))
                )
                & (~allowed_src_atk["norm_hash"].isin(f_tr_hashes))
            ]
            for d in SOURCE_DOMAINS
        }
        f_va_df, f_va_meta = _build_balanced_split(
            f"lofo_{fold}_D_val",
            list(SOURCE_DOMAINS),
            f_va_ben,
            f_va_atk,
            target_benign=int(splits_cfg["D_val"]["benign"]),
            target_malicious=int(splits_cfg["D_val"]["malicious"]),
            ratio_ben_per_mal=9,
            attack_id_caps=attack_id_caps,
            template_id_caps=template_id_caps,
            seed=_derive_seed(split_seed, "lofo", fold),
        )

        f_te_atk = dom_a_atk.loc[
            dom_a_atk["tamper_method"].isin(held_tamper_set)
            & (dom_a_atk["tamper_family"] == held_family)
        ]
        f_te_df, f_te_meta = _build_balanced_split(
            f"lofo_{fold}_T_lofo",
            [HELD_OUT_DOMAIN],
            {HELD_OUT_DOMAIN: domain_a_pools["A_ben_2"]},
            {HELD_OUT_DOMAIN: f_te_atk},
            target_benign=int(splits_cfg["T_lofo"]["benign"]),
            target_malicious=int(splits_cfg["T_lofo"]["malicious"]),
            ratio_ben_per_mal=9,
            attack_id_caps=attack_id_caps,
            template_id_caps=template_id_caps,
            seed=_derive_seed(split_seed, "lofo", fold),
        )

        lofo_splits_runtime[fold] = {
            "held_out_family": held_family,
            "held_out_tampers": held_tampers,
            "D_train": _extract_lightweight(f_tr_df),
            "D_val": _extract_lightweight(f_va_df),
            "T_lofo": _extract_lightweight(f_te_df),
        }
        lofo_manifest_folds[fold] = {
            "held_out_family": held_family,
            "is_hard_gpu_fold": fold in set(lofo_cfg.get("hard_gpu_folds", [])),
            "held_out_tampers": held_tampers,
            "splits": {
                "D_train": f_tr_meta,
                "D_val": f_va_meta,
                "T_lofo": f_te_meta,
            },
            "parquet_files": {},
        }

    # 13. Mandatory Gate 1 Leakage Verification BEFORE writing Parquet/manifests
    gate1_report = verify_gate1_invariants(
        standard_splits,
        domain_a_pools,
        tamper_manifest,
        lofo_splits_runtime,
        removed_admin_template_ids=removed_admin_ids,
    )

    # 14. Write standard and LOFO Parquet files atomically + record SHA-256 hashes
    std_dir = processed_dir / "standard"
    std_parquet_info: dict[str, dict[str, Any]] = {}
    for split_name, split_df in standard_splits.items():
        pq_path = std_dir / f"{split_name}.parquet"
        _atomic_write_parquet(split_df, pq_path)
        std_parquet_info[split_name] = {
            "path": str(pq_path),
            "rows": int(len(split_df)),
            "sha256": sha256_file(pq_path),
        }

    # Also persist A_ben_3 pool cleanly for reproducible H3 inspection
    a_ben_3_pq = std_dir / "A_ben_3.parquet"
    _atomic_write_parquet(_extract_lightweight(domain_a_pools["A_ben_3"]), a_ben_3_pq)
    std_parquet_info["A_ben_3"] = {
        "path": str(a_ben_3_pq),
        "rows": int(len(domain_a_pools["A_ben_3"])),
        "sha256": sha256_file(a_ben_3_pq),
    }

    for fold, bundle in lofo_splits_runtime.items():
        fold_dir = processed_dir / "lofo" / fold
        for part_name in ("D_train", "D_val", "T_lofo"):
            pq_path = fold_dir / f"{part_name}.parquet"
            _atomic_write_parquet(bundle[part_name], pq_path)
            lofo_manifest_folds[fold]["parquet_files"][part_name] = {
                "path": str(pq_path),
                "rows": int(len(bundle[part_name])),
                "sha256": sha256_file(pq_path),
            }

    # Symmetric zero-overlap audit stats (norm_hash overlap of OOD test slices vs D_train)
    ood_vs_train_overlap: dict[str, dict[str, Any]] = {}
    for ood_name in ("T_unseen_tamper", "T_unseen_domain", "T_double_ood"):
        ood_df = standard_splits[ood_name]
        ov_mask = ood_df["norm_hash"].isin(train_norm_hashes)
        ood_vs_train_overlap[ood_name] = {
            "total_rows": int(len(ood_df)),
            "overlapping_rows_with_D_train": int(ov_mask.sum()),
            "overlap_rate": round(float(ov_mask.mean()), 6) if len(ood_df) > 0 else 0.0,
        }

    # 15. Write remaining atomic manifests: data_audit.json, split_manifest.json, lofo_manifest.json
    data_audit_payload = {
        "spec_version": SPEC_VERSION,
        "config_hash": cfg_hash,
        "created_at": utc_now_iso(),
        "seed": split_seed,
        "ingestion": {
            "raw_rows_before_insider_filter": raw_count_before_insider,
            "insider_rows_excluded": int(insider_excluded_count),
            "canonicalization": canon_stats,
            "rows_before_group_dedup": rows_before_dedup,
            "rows_after_group_dedup": rows_after_dedup,
        },
        "insider_audit": insider_audit,
        "cross_label_conflict_purge": conflict_audit,
        "admin_template_exclusion": admin_audit,
        "suspicious_attack_audit": suspicious_audit,
        "hard_negatives": hard_neg_status,
    }
    atomic_write_json(manifests_dir / "data_audit.json", data_audit_payload)

    split_manifest_payload = {
        "spec_version": SPEC_VERSION,
        "config_hash": cfg_hash,
        "created_at": utc_now_iso(),
        "seed": split_seed,
        "template_allocations": template_alloc_meta,
        "source_template_ids": source_template_splits,
        "domain_a_benign_pools": {
            pool: {
                "template_ids": a_pool_tids[pool],
                "template_count": int(len(a_pool_tids[pool])),
                "available_rows": int(len(domain_a_pools[pool])),
                "cross_pool_norm_hash_dropped": int(domain_a_pool_dedup_dropped[pool]),
            }
            for pool in ("A_ben_1", "A_ben_2", "A_ben_3")
        },
        "splits": standard_metas,
        "hard_negatives": hard_neg_status,
        "ood_vs_train_norm_hash_audit": ood_vs_train_overlap,
        "parquet_files": std_parquet_info,
        "gate1_passed": bool(gate1_report["passed"]),
        "gate1_verification": gate1_report,
    }
    atomic_write_json(manifests_dir / "split_manifest.json", split_manifest_payload)

    lofo_manifest_payload = {
        "spec_version": SPEC_VERSION,
        "config_hash": cfg_hash,
        "created_at": utc_now_iso(),
        "seed": split_seed,
        "fast_folds": fast_folds,
        "hard_gpu_folds": list(lofo_cfg.get("hard_gpu_folds", [])),
        "lofo_test_domain": str(lofo_cfg.get("lofo_test_domain", HELD_OUT_DOMAIN)),
        "lofo_benign_pool": str(lofo_cfg.get("lofo_benign_pool", "A_ben_2")),
        "folds": lofo_manifest_folds,
        "gate1_passed": bool(gate1_report["passed"]),
        "gate1_verification": {
            "passed": gate1_report["passed"],
            "lofo_folds": gate1_report["checks"]["lofo_folds"],
        },
    }
    atomic_write_json(
        manifests_dir / str(lofo_cfg.get("manifest_filename", "lofo_manifest.json")),
        lofo_manifest_payload,
    )

    return {
        "config_hash": cfg_hash,
        "seed": split_seed,
        "manifests_dir": str(manifests_dir),
        "processed_data_dir": str(processed_dir),
        "data_audit": data_audit_payload,
        "tamper_audit": tamper_audit,
        "tamper_manifest": tamper_manifest,
        "split_manifest": split_manifest_payload,
        "lofo_manifest": lofo_manifest_payload,
        "gate1_verification": gate1_report,
    }


__all__ = [
    "HELD_OUT_DOMAIN",
    "LIGHTWEIGHT_COLUMNS",
    "SOURCE_DOMAINS",
    "audit_trivial_tampers",
    "build_standard_and_lofo_splits",
    "exclude_shared_admin_templates",
    "export_suspicious_attack_audit",
    "purge_cross_label_conflicts",
    "verify_gate1_invariants",
]
