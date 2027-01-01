"""Non-oracle RFC protocol canonicalization & budgeted tokenization (Step 1).

Implements ``SQLi_Hybrid_Spec.md`` §1.1 (deterministic ``user_inputs`` extraction)
and §2.1 (4-stage non-oracle RFC protocol canonicalization + Stage 4 budgeted
per-parameter WordPiece tokenization).

Anti-leakage invariant: NEVER unwraps or strips MySQL versioned comments
(``/*!...*/``), block comments (``/*...*/``), ``+``, IIS ``%u``, ``0x``, or ``CHAR()``.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import unicodedata
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

# Stage 0 regexes (strictly pre-mutation on s0)
_RE_PCT_VALID = re.compile(r"%[0-9A-Fa-f]{2}")
_RE_PCT_BAD = re.compile(r"%(?![0-9A-Fa-f]{2})")

# Stage 2 regex: strictly semicolon-terminated HTML character references
_RE_HTML_ENTITY = re.compile(r"&(?:#\d{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z]{2,12});")

# Stage 3 regexes: whitespace audit & collapse
_RE_WS_OBF = re.compile(r"[\t\n\r\v\f\xa0]")
_RE_WS_TOTAL = re.compile(r"[\s\x0b\x0c\xa0]")
_RE_WS_COLLAPSE = re.compile(r"[\s\x0b\x0c\xa0]+")

# Pure-ASCII fast-path disqualifier: matches any char that could trigger Stage 0 % telemetry,
# Stage 1 null stripping, Stage 2 decoding, or Stage 3 non-space whitespace handling
# (including ASCII separators \x1c-\x1f which Python's Unicode \s matches).
_RE_FASTPATH_DISQUALIFY = re.compile(r"[%&\x00\t\n\r\x0b\x0c\x1c-\x1f]")

# Precomputed byte translation tables for C-speed ASCII [A-Za-z] case-alternation rate
_CASE_TABLE = bytearray(256)
for _byte_val in range(ord("A"), ord("Z") + 1):
    _CASE_TABLE[_byte_val] = ord("U")
for _byte_val in range(ord("a"), ord("z") + 1):
    _CASE_TABLE[_byte_val] = ord("L")
_CASE_TRANS_TABLE = bytes(_CASE_TABLE)
_NON_ASCII_ALPHA_BYTES = bytes(
    b for b in range(256) if not (ord("A") <= b <= ord("Z") or ord("a") <= b <= ord("z"))
)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "x_raw",
    "x_norm",
    "norm_hash",
    "raw_len",
    "raw_entropy",
    "case_alt_rate",
    "pct_valid_count",
    "pct_bad_count",
    "inv_stripped_count",
    "decode_depth",
    "ws_obf_count",
    "ws_total_count",
)


@dataclass(frozen=True)
class CanonicalRecord:
    """Result of Stages 0–3 RFC canonicalization on a single user_inputs payload."""

    x_raw: str
    x_norm: str
    norm_hash: str
    raw_len: int
    raw_entropy: float
    case_alt_rate: float
    pct_valid_count: int
    pct_bad_count: int
    inv_stripped_count: int
    decode_depth: int
    ws_obf_count: int
    ws_total_count: int


def _is_missing(value: Any) -> bool:
    """Return True for None, float NaN, numpy NaN, pandas NA, and pandas NaT."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, (str, bytes, bytearray, dict, list, tuple, int, bool)):
        return False
    type_name = type(value).__name__
    if type_name in ("NAType", "NaTType"):
        return True
    try:
        return bool(value != value)
    except Exception:
        return False


def _extract_json_scalars(obj: Any, out: list[str]) -> None:
    """Recursively extract non-None scalar values in deterministic key-sorted order."""
    if obj is None:
        return
    if isinstance(obj, dict):
        for key in sorted(obj.keys(), key=str):
            _extract_json_scalars(obj[key], out)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _extract_json_scalars(item, out)
        return
    if isinstance(obj, bool):
        out.append("true" if obj else "false")
        return
    if isinstance(obj, str):
        out.append(obj)
        return
    out.append(str(obj))


def extract_user_inputs(raw_value: Any) -> tuple[str, tuple[str, ...]]:
    """Extract scalar parameter values in deterministic key-sorted order.

    Returns ``(x_raw, params_tuple)`` where ``x_raw`` joins ``params_tuple``
    with a single ASCII space ``" "``.
    """
    if _is_missing(raw_value):
        return "", ()

    if isinstance(raw_value, (dict, list, tuple)):
        scalars: list[str] = []
        _extract_json_scalars(raw_value, scalars)
        params = tuple(scalars)
        return " ".join(params), params

    if isinstance(raw_value, (bytes, bytearray)):
        s = raw_value.decode("utf-8", errors="replace")
    elif isinstance(raw_value, str):
        s = raw_value
    else:
        s = str(raw_value)

    stripped = s.strip()
    if stripped and stripped[0] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            scalars = []
            _extract_json_scalars(parsed, scalars)
            params = tuple(scalars)
            return " ".join(params), params

    return s, (s,)


def extract_user_inputs_str(raw_value: Any) -> str:
    """Return only the joined ``x_raw`` string from :func:`extract_user_inputs`."""
    x_raw, _ = extract_user_inputs(raw_value)
    return x_raw


def _truncate_utf8(x_raw: str, max_lex_bytes: int) -> tuple[str, bytes]:
    """Truncate ``x_raw`` cleanly to ``max_lex_bytes`` UTF-8 bytes without splitting codepoints."""
    raw_encoded = x_raw.encode("utf-8")
    if len(raw_encoded) <= max_lex_bytes:
        return x_raw, raw_encoded
    if max_lex_bytes <= 0:
        return "", b""
    s0 = raw_encoded[:max_lex_bytes].decode("utf-8", errors="ignore")
    return s0, s0.encode("utf-8")


def _byte_entropy(raw_bytes: bytes) -> float:
    """Compute Shannon byte entropy in bits (0.0 for empty or constant input)."""
    n = len(raw_bytes)
    if n == 0:
        return 0.0
    counts = Counter(raw_bytes)
    if len(counts) <= 1:
        return 0.0
    log2 = math.log2
    entropy = -sum((count / n) * log2(count / n) for count in counts.values())
    return 0.0 if entropy == 0.0 else entropy


def _case_alt_rate(s0: str, raw_bytes: bytes) -> float:
    """Compute case-alternation rate over ASCII alphabetic characters ``[A-Za-z]`` in ``s0``."""
    if not s0:
        return 0.0
    if s0.isascii() and (s0.islower() or s0.isupper()):
        return 0.0
    flags = raw_bytes.translate(_CASE_TRANS_TABLE, _NON_ASCII_ALPHA_BYTES)
    n_alpha = len(flags)
    if n_alpha < 2:
        return 0.0
    transitions = flags.count(b"UL") + flags.count(b"LU")
    return transitions / (n_alpha - 1)


def _stage1_nfkc_strip(s0: str) -> tuple[str, int]:
    """Stage 1: Unicode NFKC normalization followed by ``\\x00`` and ``Cf`` stripping."""
    if s0.isascii():
        inv_count = s0.count("\x00")
        if inv_count:
            return s0.replace("\x00", ""), inv_count
        return s0, 0
    s = unicodedata.normalize("NFKC", s0)
    if s.isascii():
        inv_count = s.count("\x00")
        if inv_count:
            return s.replace("\x00", ""), inv_count
        return s, 0
    kept: list[str] = []
    inv_count = 0
    cat = unicodedata.category
    for ch in s:
        if ch == "\x00" or cat(ch) == "Cf":
            inv_count += 1
        else:
            kept.append(ch)
    if inv_count:
        return "".join(kept), inv_count
    return s, 0


def _unescape_html_match(match: re.Match[str]) -> str:
    return html.unescape(match.group(0))


def _stage2_decode(s: str) -> tuple[str, int]:
    """Stage 2: Bounded ``R_max = 2`` RFC 3986 percent-decode + strict HTML entity decode."""
    decode_depth = 0
    for r in (1, 2):
        prev = s
        if "%" in s:
            s = urllib.parse.unquote(s)
        if "&" in s and ";" in s:
            s = _RE_HTML_ENTITY.sub(_unescape_html_match, s)
        if s == prev:
            break
        decode_depth = r
    return s, decode_depth


def _stage3_ws_norm(s: str) -> tuple[str, str, int, int]:
    """Stage 3: Whitespace audit, whitespace collapse, strip, lower, and SHA-256 hash."""
    ws_obf_count = len(_RE_WS_OBF.findall(s))
    ws_total_count = len(_RE_WS_TOTAL.findall(s))
    x_norm = _RE_WS_COLLAPSE.sub(" ", s).strip().lower()
    norm_hash = hashlib.sha256(x_norm.encode("utf-8")).hexdigest()
    return x_norm, norm_hash, ws_obf_count, ws_total_count


def _is_ascii_fastpath(s: str, max_lex_bytes: int) -> bool:
    """Return True iff ``s`` can use the bit-identical pure-ASCII fast path."""
    return (
        len(s) <= max_lex_bytes
        and s.isascii()
        and _RE_FASTPATH_DISQUALIFY.search(s) is None
        and "  " not in s
        and (not s or (s[0] != " " and s[-1] != " "))
    )


def canonicalize_payload(x_raw: str, *, max_lex_bytes: int = 4096) -> CanonicalRecord:
    """Run Stages 0–3 (telemetry -> NFKC/strip -> RFC/HTML decode -> ws/lower)."""
    if not isinstance(x_raw, str):
        x_raw = "" if _is_missing(x_raw) else str(x_raw)

    if _is_ascii_fastpath(x_raw, max_lex_bytes):
        raw_bytes = x_raw.encode("ascii")
        x_norm = x_raw.lower()
        return CanonicalRecord(
            x_raw=x_raw,
            x_norm=x_norm,
            norm_hash=hashlib.sha256(x_norm.encode("ascii")).hexdigest(),
            raw_len=len(raw_bytes),
            raw_entropy=_byte_entropy(raw_bytes),
            case_alt_rate=_case_alt_rate(x_raw, raw_bytes),
            pct_valid_count=0,
            pct_bad_count=0,
            inv_stripped_count=0,
            decode_depth=0,
            ws_obf_count=0,
            ws_total_count=x_raw.count(" "),
        )

    s0, raw_bytes = _truncate_utf8(x_raw, max_lex_bytes)

    # Stage 0: strictly pre-mutation on s0
    raw_len = len(raw_bytes)
    raw_entropy = _byte_entropy(raw_bytes)
    if "%" in s0:
        pct_valid_count = len(_RE_PCT_VALID.findall(s0))
        pct_bad_count = len(_RE_PCT_BAD.findall(s0))
    else:
        pct_valid_count = 0
        pct_bad_count = 0
    case_alt_rate = _case_alt_rate(s0, raw_bytes)

    # Stage 1: NFKC + null/Cf stripping (STRICTLY before decoding)
    s, inv_stripped_count = _stage1_nfkc_strip(s0)

    # Stage 2: bounded R_max = 2 RFC 3986 + semicolon-terminated HTML decoding
    s, decode_depth = _stage2_decode(s)

    # Stage 3: whitespace audit, collapse, strip, lower, SHA-256
    x_norm, norm_hash, ws_obf_count, ws_total_count = _stage3_ws_norm(s)

    return CanonicalRecord(
        x_raw=s0,
        x_norm=x_norm,
        norm_hash=norm_hash,
        raw_len=raw_len,
        raw_entropy=raw_entropy,
        case_alt_rate=case_alt_rate,
        pct_valid_count=pct_valid_count,
        pct_bad_count=pct_bad_count,
        inv_stripped_count=inv_stripped_count,
        decode_depth=decode_depth,
        ws_obf_count=ws_obf_count,
        ws_total_count=ws_total_count,
    )


def canonicalize_series(
    values: Iterable[Any],
    *,
    max_lex_bytes: int = 4096,
    extract_inputs: bool = False,
) -> pd.DataFrame:
    """Fast batch canonicalization returning a DataFrame bit-identical to ``canonicalize_payload``.

    When ``extract_inputs=False`` (default), each string item is treated directly as ``x_raw``
    so every column is 100% bit-identical to :func:`canonicalize_payload`. Missing values
    (``None``, ``NaN``, ``pd.NA``) are normalized to ``""``. Set ``extract_inputs=True`` to run
    :func:`extract_user_inputs_str` on each element prior to canonicalization.
    """
    import pandas as pd

    col_x_raw: list[str] = []
    col_x_norm: list[str] = []
    col_norm_hash: list[str] = []
    col_raw_len: list[int] = []
    col_raw_entropy: list[float] = []
    col_case_alt_rate: list[float] = []
    col_pct_valid: list[int] = []
    col_pct_bad: list[int] = []
    col_inv_stripped: list[int] = []
    col_decode_depth: list[int] = []
    col_ws_obf: list[int] = []
    col_ws_total: list[int] = []

    disqualify_search = _RE_FASTPATH_DISQUALIFY.search
    sha256 = hashlib.sha256
    byte_entropy = _byte_entropy
    case_alt_rate_fn = _case_alt_rate

    for val in values:
        if extract_inputs:
            s = extract_user_inputs_str(val)
        elif isinstance(val, str):
            s = val
        elif _is_missing(val):
            s = ""
        else:
            s = str(val)

        if (
            len(s) <= max_lex_bytes
            and s.isascii()
            and disqualify_search(s) is None
            and "  " not in s
            and (not s or (s[0] != " " and s[-1] != " "))
        ):
            raw_bytes = s.encode("ascii")
            x_norm = s.lower()
            col_x_raw.append(s)
            col_x_norm.append(x_norm)
            col_norm_hash.append(sha256(x_norm.encode("ascii")).hexdigest())
            col_raw_len.append(len(raw_bytes))
            col_raw_entropy.append(byte_entropy(raw_bytes))
            col_case_alt_rate.append(case_alt_rate_fn(s, raw_bytes))
            col_pct_valid.append(0)
            col_pct_bad.append(0)
            col_inv_stripped.append(0)
            col_decode_depth.append(0)
            col_ws_obf.append(0)
            col_ws_total.append(s.count(" "))
        else:
            rec = canonicalize_payload(s, max_lex_bytes=max_lex_bytes)
            col_x_raw.append(rec.x_raw)
            col_x_norm.append(rec.x_norm)
            col_norm_hash.append(rec.norm_hash)
            col_raw_len.append(rec.raw_len)
            col_raw_entropy.append(rec.raw_entropy)
            col_case_alt_rate.append(rec.case_alt_rate)
            col_pct_valid.append(rec.pct_valid_count)
            col_pct_bad.append(rec.pct_bad_count)
            col_inv_stripped.append(rec.inv_stripped_count)
            col_decode_depth.append(rec.decode_depth)
            col_ws_obf.append(rec.ws_obf_count)
            col_ws_total.append(rec.ws_total_count)

    return pd.DataFrame(
        {
            "x_raw": col_x_raw,
            "x_norm": col_x_norm,
            "norm_hash": col_norm_hash,
            "raw_len": col_raw_len,
            "raw_entropy": col_raw_entropy,
            "case_alt_rate": col_case_alt_rate,
            "pct_valid_count": col_pct_valid,
            "pct_bad_count": col_pct_bad,
            "inv_stripped_count": col_inv_stripped,
            "decode_depth": col_decode_depth,
            "ws_obf_count": col_ws_obf,
            "ws_total_count": col_ws_total,
        }
    )


def canonicalize_norm_and_hash(
    values: Iterable[str],
    *,
    max_lex_bytes: int = 4096,
) -> tuple[list[str], list[str]]:
    """Ultra-fast streaming canonicalization returning only ``(x_norm_list, norm_hash_list)``.

    Guaranteed 100% identical to ``(rec.x_norm, rec.norm_hash)`` from :func:`canonicalize_payload`
    while skipping Stage 0/3 telemetry calculations for high-throughput multi-million-row ingestion.
    """
    x_norms: list[str] = []
    norm_hashes: list[str] = []

    disqualify_search = _RE_FASTPATH_DISQUALIFY.search
    ws_collapse_sub = _RE_WS_COLLAPSE.sub
    sha256 = hashlib.sha256
    truncate_utf8 = _truncate_utf8
    stage1 = _stage1_nfkc_strip
    stage2 = _stage2_decode

    for val in values:
        if isinstance(val, str):
            s = val
        elif _is_missing(val):
            s = ""
        else:
            s = str(val)

        if (
            len(s) <= max_lex_bytes
            and s.isascii()
            and disqualify_search(s) is None
            and "  " not in s
            and (not s or (s[0] != " " and s[-1] != " "))
        ):
            x_norm = s.lower()
            x_norms.append(x_norm)
            norm_hashes.append(sha256(x_norm.encode("ascii")).hexdigest())
        else:
            s0, _ = truncate_utf8(s, max_lex_bytes)
            s1, _ = stage1(s0)
            s2, _ = stage2(s1)
            x_norm = ws_collapse_sub(" ", s2).strip().lower()
            x_norms.append(x_norm)
            norm_hashes.append(sha256(x_norm.encode("utf-8")).hexdigest())

    return x_norms, norm_hashes


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` without special tokens across HF and lightweight mock tokenizers."""
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(tok) for tok in ids]


def _slice_head_tail(tokens: list[int], budget: int) -> list[int]:
    """Retain ``ceil(0.67 * budget)`` head tokens + ``budget - head`` tail tokens."""
    if budget <= 0:
        return []
    if len(tokens) <= budget:
        return tokens
    head = math.ceil(0.67 * budget)
    if head > budget:
        head = budget
    tail = budget - head
    if tail > 0:
        return tokens[:head] + tokens[-tail:]
    return tokens[:head]


def tokenize_budgeted(
    params: Sequence[str],
    tokenizer: Any,
    *,
    max_tokens: int = 192,
) -> dict[str, list[int]]:
    """Budgeted per-parameter WordPiece tokenization guaranteeing ``sum(b_m) <= max_tokens - 2``.

    Supports both HuggingFace tokenizers and lightweight mock tokenizers (defaulting to
    ``cls_token_id=101`` and ``sep_token_id=102`` if attributes are absent or ``None``).
    """
    if isinstance(params, str):
        params = (params,)

    cls_raw = getattr(tokenizer, "cls_token_id", None)
    sep_raw = getattr(tokenizer, "sep_token_id", None)
    cls_id = 101 if cls_raw is None else int(cls_raw)
    sep_id = 102 if sep_raw is None else int(sep_raw)

    if max_tokens <= 0:
        return {"input_ids": [], "attention_mask": []}
    if max_tokens == 1:
        return {"input_ids": [cls_id], "attention_mask": [1]}

    budget_total = max(0, max_tokens - 2)
    kept: list[int]

    if len(params) == 0 or budget_total == 0:
        kept = []
    elif len(params) == 1:
        text = params[0]
        tokens = _encode_no_special(tokenizer, text) if text else []
        kept = _slice_head_tail(tokens, budget_total)
    else:
        tok_lists: list[list[int]] = []
        for param in params:
            if not param:
                continue
            toks = _encode_no_special(tokenizer, param)
            if toks:
                tok_lists.append(toks)

        if not tok_lists:
            kept = []
        elif len(tok_lists) == 1:
            kept = _slice_head_tail(tok_lists[0], budget_total)
        else:
            total_len = sum(len(t) for t in tok_lists)
            if total_len <= budget_total:
                kept = [tid for t in tok_lists for tid in t]
            elif len(tok_lists) > budget_total:
                kept = [t[0] for t in tok_lists[:budget_total]]
            else:
                n_params = len(tok_lists)
                budgets = [0] * n_params
                active = list(range(n_params))
                remaining = budget_total

                while active:
                    base = remaining // len(active)
                    newly_locked = [idx for idx in active if len(tok_lists[idx]) <= base]
                    if not newly_locked:
                        for idx in active:
                            budgets[idx] = base
                        break
                    for idx in newly_locked:
                        tok_len = len(tok_lists[idx])
                        budgets[idx] = tok_len
                        remaining -= tok_len
                    locked_set = set(newly_locked)
                    active = [idx for idx in active if idx not in locked_set]

                assert sum(budgets) <= budget_total
                kept = []
                for toks, b_m in zip(tok_lists, budgets):
                    if b_m <= 0:
                        continue
                    kept.extend(_slice_head_tail(toks, b_m))

    input_ids = [cls_id, *kept, sep_id]
    assert len(input_ids) <= max_tokens
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
    }


__all__ = [
    "CANONICAL_COLUMNS",
    "CanonicalRecord",
    "canonicalize_norm_and_hash",
    "canonicalize_payload",
    "canonicalize_series",
    "extract_user_inputs",
    "extract_user_inputs_str",
    "tokenize_budgeted",
]
