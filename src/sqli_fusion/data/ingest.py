"""Dataset downloading, version pinning, insider auditing, and ingestion (Step 1)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from sqli_fusion import SPEC_VERSION
from sqli_fusion.provenance import atomic_write_json, utc_now_iso

logger = logging.getLogger(__name__)

ZENODO_RECORD_ID = "19627322"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

DOMAIN_CSV_MAP: dict[str, str] = {
    "A_OurAirports": "a-a.csv",
    "B_Sakila": "b-b.csv",
    "C_AdventureWorks": "c-c.csv",
    "D_OracleHR": "d-d.csv",
}

# Explicitly exclude `full_query` to cut RAM ~70% and prevent input leakage.
SUPERVIZ26_USECOLS: tuple[str, ...] = (
    "label",
    "user_inputs",
    "attack_stage",
    "tamper_method",
    "attack_status",
    "statement_type",
    "query_template_id",
    "attack_id",
    "attack_technique",
    "split",
)

NITVOB_FALLBACK_SHA = "eb638e6a97ea513ecb49915930bf42fc84c7fa0d"
_DEFAULT_NITVOB_REPO_URL = "https://github.com/nitvob/sqli-detector"

HARD_NEGATIVE_URLS: dict[str, tuple[str, ...]] = {
    "XSS_dataset.csv": (
        "https://raw.githubusercontent.com/WebSec-ext/DataSet/main/XSS_dataset.csv",
        "https://raw.githubusercontent.com/srenikuntla1/xss_attack_detection/main/XSS_dataset.csv",
    ),
    "normalTrafficTest.txt": (
        "https://raw.githubusercontent.com/baksakal/"
        "HTTP-DATASET-CSIC-2010-MACHINE-LEARNING-GUI-AND-SERVER/main/normalTrafficTest.txt",
    ),
    "httpparams2015_payload_full.csv": (
        "https://raw.githubusercontent.com/Morzeux/HttpParamsDataset/master/payload_full.csv",
    ),
    "ag_news_test.csv": (
        "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
    ),
}

NITVOB_ASSET_URLS: dict[str, str] = {
    "SQL_Query_Dataset.csv": (
        f"https://raw.githubusercontent.com/nitvob/sqli-detector/"
        f"{NITVOB_FALLBACK_SHA}/SQL%20Query%20Dataset.csv"
    ),
    "SQL_Injection_Detection_BERT.ipynb": (
        f"https://raw.githubusercontent.com/nitvob/sqli-detector/"
        f"{NITVOB_FALLBACK_SHA}/SQL_Injection_Detection_BERT.ipynb"
    ),
}
_WEIGHT_EXTENSIONS: tuple[str, ...] = (
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".pkl",
    ".joblib",
    ".onnx",
)
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_HTTP_USER_AGENT = "sqli-hybrid-fusion/0.1 (research-reproducibility)"

_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "domain",
    "split",
    "attack_stage",
    "tamper_method",
    "attack_status",
    "statement_type",
    "attack_technique",
    "query_template_id",
    "attack_id",
)

_SQL_HOMONYM_RE = re.compile(
    r"\b(?:select|from|where|order|group|union|update|drop|table|or|and)\b|'",
    re.IGNORECASE,
)
_HTTP_REQ_LINE_RE = re.compile(
    r"^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)\s+HTTP/\d+\.\d+\s*$",
    re.IGNORECASE,
)


def _http_get_json(url: str, *, timeout: int = 30, headers: dict[str, str] | None = None) -> Any:
    """Fetch and decode JSON from an HTTP(S) endpoint using stdlib urllib."""
    req_headers = {"User-Agent": _HTTP_USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _parse_zenodo_files(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract {filename: {url, size, checksum}} from Zenodo API record JSON."""
    parsed: dict[str, dict[str, Any]] = {}
    for entry in metadata.get("files", []):
        key = entry.get("key") or entry.get("filename")
        if not key:
            continue
        links = entry.get("links") or {}
        url = links.get("self") or links.get("download")
        if not url:
            continue
        size = int(entry["size"]) if entry.get("size") is not None else None
        checksum = entry.get("checksum")
        parsed[str(key)] = {
            "url": str(url),
            "size": size,
            "checksum": str(checksum) if checksum is not None else None,
        }
    return parsed


def _parse_expected_md5(checksum: str | None) -> str | None:
    """Extract lowercase hex md5 digest from Zenodo checksum string like 'md5:...'."""
    if not checksum:
        return None
    parts = checksum.split(":", 1)
    if len(parts) == 2 and parts[0].strip().lower() == "md5":
        return parts[1].strip().lower()
    return None


def _stream_download_file(
    url: str,
    dest_path: Path,
    *,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    timeout: int = 60,
    max_retries: int = 3,
    desc: str | None = None,
) -> None:
    """Stream-download url in 1 MB chunks to a sibling .tmp file and atomically swap."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.tmp")
    last_error: Exception | None = None

    for attempt in range(1, max(1, max_retries) + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _HTTP_USER_AGENT})
            bytes_written = 0
            md5 = hashlib.md5() if expected_md5 else None
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                header_len = resp.headers.get("Content-Length")
                total = expected_size if expected_size is not None else (
                    int(header_len) if header_len and header_len.isdigit() else None
                )
                with (
                    tmp_path.open("wb") as handle,
                    tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=desc or dest_path.name,
                        leave=True,
                    ) as progress,
                ):
                    while True:
                        chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        handle.write(chunk)
                        bytes_written += len(chunk)
                        if md5 is not None:
                            md5.update(chunk)
                        progress.update(len(chunk))
                    handle.flush()
                    os.fsync(handle.fileno())

            if expected_size is not None and bytes_written != expected_size:
                raise ValueError(
                    f"Size mismatch for {dest_path.name}: "
                    f"got {bytes_written} bytes, expected {expected_size}"
                )
            if md5 is not None and expected_md5 is not None:
                actual_md5 = md5.hexdigest().lower()
                if actual_md5 != expected_md5:
                    raise ValueError(
                        f"MD5 mismatch for {dest_path.name}: "
                        f"got {actual_md5}, expected {expected_md5}"
                    )

            os.replace(tmp_path, dest_path)
            return
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            last_error = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt >= max(1, max_retries):
                break
            backoff = min(2**attempt, 30)
            logger.warning(
                "Download attempt %d/%d failed for %s (%s); retrying in %ds",
                attempt,
                max_retries,
                dest_path.name,
                exc,
                backoff,
            )
            time.sleep(backoff)

    raise RuntimeError(
        f"Failed to download {dest_path.name} after {max(1, max_retries)} attempts: {last_error}"
    ) from last_error


def download_superviz26(
    raw_dir: Path,
    *,
    force: bool = False,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Path]:
    """Download the 4 Superviz26-SQL CSV files from Zenodo record 19627322.

    Streams in 1 MB chunks to sibling .tmp files, verifies expected byte sizes
    (and MD5 checksums when provided by Zenodo), and atomically replaces targets.
    """
    target_dir = Path(raw_dir) / "superviz26"
    target_dir.mkdir(parents=True, exist_ok=True)

    metadata = _http_get_json(ZENODO_API_URL, timeout=timeout)
    zenodo_files = _parse_zenodo_files(metadata)

    local_paths: dict[str, Path] = {}
    for domain, filename in DOMAIN_CSV_MAP.items():
        if filename not in zenodo_files:
            raise KeyError(
                f"Expected file {filename!r} for domain {domain!r} not found in "
                f"Zenodo record {ZENODO_RECORD_ID} (available: {sorted(zenodo_files)})"
            )
        info = zenodo_files[filename]
        dest_path = target_dir / filename
        expected_size = info["size"]
        expected_md5 = _parse_expected_md5(info["checksum"])

        if (
            not force
            and dest_path.is_file()
            and expected_size is not None
            and dest_path.stat().st_size == expected_size
        ):
            logger.info(
                "Skipping %s (%s): already exists with exact expected size %d bytes",
                domain,
                filename,
                expected_size,
            )
            local_paths[domain] = dest_path
            continue

        logger.info("Downloading %s (%s) from Zenodo %s", domain, filename, ZENODO_RECORD_ID)
        _stream_download_file(
            info["url"],
            dest_path,
            expected_size=expected_size,
            expected_md5=expected_md5,
            timeout=timeout,
            max_retries=max_retries,
            desc=f"{domain}/{filename}",
        )
        local_paths[domain] = dest_path

    return local_paths


def _series_is_malicious(series: pd.Series) -> pd.Series:
    """Return boolean mask identifying label == 1 regardless of int/str dtype."""
    if pd.api.types.is_numeric_dtype(series.dtype):
        return (series == 1).fillna(False)
    return series.astype(str).str.strip().eq("1")


def _series_contains_ci(series: pd.Series, needle: str) -> pd.Series:
    """Case-insensitive substring check optimized for categorical columns."""
    needle_low = needle.lower()
    if isinstance(series.dtype, pd.CategoricalDtype):
        matching = [cat for cat in series.cat.categories if needle_low in str(cat).lower()]
        if not matching:
            return pd.Series(False, index=series.index, dtype=bool)
        return series.isin(matching).fillna(False)
    return series.astype(str).str.lower().str.contains(needle_low, regex=False, na=False)


def _series_equals_ci(series: pd.Series, target: str) -> pd.Series:
    """Case-insensitive stripped equality check optimized for categorical columns."""
    target_low = target.lower()
    if isinstance(series.dtype, pd.CategoricalDtype):
        matching = [cat for cat in series.cat.categories if str(cat).strip().lower() == target_low]
        if not matching:
            return pd.Series(False, index=series.index, dtype=bool)
        return series.isin(matching).fillna(False)
    return series.astype(str).str.strip().str.lower().eq(target_low)


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    """Return JSON-safe {str_value: int_count} sorted by descending count."""
    counts = series.value_counts(dropna=False)
    items = [(str(k), int(v)) for k, v in counts.items() if int(v) > 0]
    items.sort(key=lambda pair: (-pair[1], pair[0]))
    return dict(items)


def audit_insider_rows(df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
    """Identify direct-connection insider attack rows and summarize attack metadata.

    A row is flagged as an insider row iff ``label == 1`` AND any of:
      - ``attack_technique`` contains ``"insider"`` (case-insensitive)
      - ``attack_stage`` contains ``"insider"`` (case-insensitive)
      - ``statement_type`` equals ``"internal"`` (case-insensitive)
      - ``attack_id`` contains ``"insider"`` (case-insensitive)
    """
    if "label" in df.columns:
        mal_mask = _series_is_malicious(df["label"])
    else:
        mal_mask = pd.Series(False, index=df.index, dtype=bool)

    rule_hits: dict[str, int] = {}
    any_insider_signal = pd.Series(False, index=df.index, dtype=bool)

    if "attack_technique" in df.columns:
        m = _series_contains_ci(df["attack_technique"], "insider")
        rule_hits["attack_technique_contains_insider"] = int((mal_mask & m).sum())
        any_insider_signal |= m
    if "attack_stage" in df.columns:
        m = _series_contains_ci(df["attack_stage"], "insider")
        rule_hits["attack_stage_contains_insider"] = int((mal_mask & m).sum())
        any_insider_signal |= m
    if "statement_type" in df.columns:
        m = _series_equals_ci(df["statement_type"], "internal")
        rule_hits["statement_type_equals_internal"] = int((mal_mask & m).sum())
        any_insider_signal |= m
    if "attack_id" in df.columns:
        m = _series_contains_ci(df["attack_id"], "insider")
        rule_hits["attack_id_contains_insider"] = int((mal_mask & m).sum())
        any_insider_signal |= m

    insider_mask = (mal_mask & any_insider_signal).astype(bool)
    insider_df = df.loc[insider_mask]
    mal_df = df.loc[mal_mask]

    by_domain: dict[str, int] = {}
    sample_user_inputs: dict[str, list[str]] = {}
    if "domain" in df.columns:
        domain_values = [str(d) for d in df["domain"].unique()]
        domain_values.sort()
        for dom in domain_values:
            dom_sub = insider_df.loc[insider_df["domain"].astype(str) == dom]
            by_domain[dom] = int(len(dom_sub))
            if "user_inputs" in dom_sub.columns and len(dom_sub) > 0:
                samples = (
                    dom_sub["user_inputs"]
                    .astype(str)
                    .drop_duplicates()
                    .iloc[:20]
                    .tolist()
                )
                sample_user_inputs[dom] = samples
            else:
                sample_user_inputs[dom] = []
    elif len(insider_df) > 0:
        by_domain["unknown"] = int(len(insider_df))
        if "user_inputs" in insider_df.columns:
            sample_user_inputs["unknown"] = (
                insider_df["user_inputs"].astype(str).drop_duplicates().iloc[:20].tolist()
            )

    attack_label_value_counts: dict[str, dict[str, int]] = {}
    for col in ("attack_technique", "attack_stage", "statement_type"):
        if col in mal_df.columns:
            attack_label_value_counts[col] = _value_counts_dict(mal_df[col])

    summary: dict[str, Any] = {
        "total_insider_rows": int(insider_mask.sum()),
        "total_malicious_rows": int(mal_mask.sum()),
        "by_domain": by_domain,
        "rule_hits": rule_hits,
        "sample_user_inputs": sample_user_inputs,
        "attack_label_value_counts": attack_label_value_counts,
    }
    return insider_mask, summary


def _resolve_domain_csv_paths(raw_dir: Path) -> dict[str, Path]:
    """Locate the 4 domain CSVs in raw_dir/superviz26 first, then raw_dir directly."""
    base = Path(raw_dir)
    nested = base / "superviz26"
    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for domain, filename in DOMAIN_CSV_MAP.items():
        cand_nested = nested / filename
        cand_flat = base / filename
        if cand_nested.is_file():
            resolved[domain] = cand_nested
        elif cand_flat.is_file():
            resolved[domain] = cand_flat
        else:
            missing.append(f"{domain}: expected {cand_nested} or {cand_flat}")
    if missing:
        raise FileNotFoundError(
            "Missing Superviz26-SQL CSV files:\n  - " + "\n  - ".join(missing)
        )
    return resolved


def _cast_compact_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert low-cardinality metadata columns to categorical and label to int8."""
    for col in _CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("category")
    if "label" in df.columns:
        df["label"] = df["label"].astype(np.int8)
    return df


def _counter_to_sorted_dict(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda pair: (-pair[1], pair[0])))


def load_superviz26_test_split(
    raw_dir: Path,
    *,
    exclude_insider: bool = True,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream Superviz26-SQL CSVs strictly from split='test', excluding full_query.

    Returns ``(df, ingestion_audit)``.
    """
    if chunksize <= 0:
        raise ValueError(f"chunksize must be positive, got {chunksize}")

    csv_paths = _resolve_domain_csv_paths(Path(raw_dir))
    chunks: list[pd.DataFrame] = []
    split_counts_by_domain: dict[str, dict[str, int]] = {}
    raw_attack_technique_counts: Counter[str] = Counter()
    raw_statement_type_counts: Counter[str] = Counter()
    raw_attack_stage_counts: Counter[str] = Counter()
    raw_tamper_method_counts: Counter[str] = Counter()

    total_rows_seen = 0
    total_train_seen = 0
    total_test_seen = 0
    total_other_seen = 0

    for domain, csv_path in csv_paths.items():
        dom_train = 0
        dom_test = 0
        dom_other = 0
        logger.info("Streaming %s from %s (chunksize=%d)", domain, csv_path, chunksize)

        reader = pd.read_csv(
            csv_path,
            usecols=list(SUPERVIZ26_USECOLS),
            dtype=str,
            keep_default_na=False,
            chunksize=chunksize,
        )
        for chunk in reader:
            total_rows_seen += len(chunk)
            split_norm = chunk["split"].str.strip().str.lower()
            is_test = split_norm == "test"
            is_train = split_norm == "train"

            n_test = int(is_test.sum())
            n_train = int(is_train.sum())
            n_other = int(len(chunk) - n_test - n_train)
            dom_test += n_test
            dom_train += n_train
            dom_other += n_other

            if n_test == 0:
                continue

            sub = chunk.loc[is_test].copy()
            # Validate and convert labels strictly to int8 {0, 1}.
            label_str = sub["label"].str.strip()
            valid_labels = label_str.isin(("0", "1"))
            if not bool(valid_labels.all()):
                bad_vals = sorted(label_str.loc[~valid_labels].unique().tolist())[:10]
                raise ValueError(
                    f"Unexpected label values in {domain} ({csv_path.name}): {bad_vals}"
                )
            sub["label"] = label_str.astype(np.int8)
            sub["split"] = "test"
            sub["domain"] = domain

            # Normalize empty tamper_method: "none" on label==1, "" on label==0.
            tamper_clean = sub["tamper_method"].str.strip()
            is_mal = sub["label"] == 1
            empty_tamper = tamper_clean == ""
            tamper_clean = tamper_clean.mask(is_mal & empty_tamper, "none")
            tamper_clean = tamper_clean.mask((~is_mal) & empty_tamper, "")
            sub["tamper_method"] = tamper_clean

            # Accumulate raw test-split distributions prior to insider exclusion.
            raw_attack_technique_counts.update(
                sub["attack_technique"].value_counts().to_dict()
            )
            raw_statement_type_counts.update(sub["statement_type"].value_counts().to_dict())
            raw_attack_stage_counts.update(sub["attack_stage"].value_counts().to_dict())
            raw_tamper_method_counts.update(sub["tamper_method"].value_counts().to_dict())

            # Compact per-chunk dtypes to keep peak RAM tight across ~4M test rows.
            sub = _cast_compact_dtypes(sub)
            chunks.append(sub)

        total_train_seen += dom_train
        total_test_seen += dom_test
        total_other_seen += dom_other
        split_counts_by_domain[domain] = {
            "csv_filename": csv_path.name,
            "train_rows_seen": dom_train,
            "test_rows_seen": dom_test,
            "other_split_rows_seen": dom_other,
            "total_rows_seen": dom_train + dom_test + dom_other,
        }
        logger.info(
            "Domain %s: train=%d, test=%d, other=%d",
            domain,
            dom_train,
            dom_test,
            dom_other,
        )

    if chunks:
        df = pd.concat(chunks, ignore_index=True)
        # Re-factorize after concat because differing chunk categories widen to object.
        df = _cast_compact_dtypes(df)
    else:
        empty_cols = [*SUPERVIZ26_USECOLS, "domain"]
        df = pd.DataFrame({c: pd.Series(dtype=str) for c in empty_cols})
        df = _cast_compact_dtypes(df)

    # Hard security/hygiene assertions.
    assert "full_query" not in df.columns, "Forbidden column 'full_query' must never be loaded"
    if len(df) > 0:
        non_test = int((df["split"].astype(str).str.strip().str.lower() != "test").sum())
        assert non_test == 0, f"Found {non_test} non-test rows after filtering!"

    insider_mask, insider_summary = audit_insider_rows(df)
    rows_before_insider = int(len(df))
    if exclude_insider and int(insider_mask.sum()) > 0:
        df = df.loc[~insider_mask].reset_index(drop=True)
    rows_after_insider = int(len(df))

    final_by_domain_label: dict[str, dict[str, int]] = {}
    if len(df) > 0:
        for dom in sorted(DOMAIN_CSV_MAP.keys()):
            sub_dom = df.loc[df["domain"].astype(str) == dom]
            final_by_domain_label[dom] = {
                "total": int(len(sub_dom)),
                "benign": int((sub_dom["label"] == 0).sum()),
                "malicious": int((sub_dom["label"] == 1).sum()),
            }

    audit: dict[str, Any] = {
        "zenodo_record_id": ZENODO_RECORD_ID,
        "usecols": list(SUPERVIZ26_USECOLS),
        "full_query_excluded": True,
        "exclude_insider": bool(exclude_insider),
        "total_rows_seen": total_rows_seen,
        "total_train_rows_seen": total_train_seen,
        "total_test_rows_seen": total_test_seen,
        "total_other_split_rows_seen": total_other_seen,
        "non_test_rows_remaining": 0,
        "split_counts_by_domain": split_counts_by_domain,
        "rows_before_insider_filter": rows_before_insider,
        "rows_excluded_insider": rows_before_insider - rows_after_insider,
        "rows_after_insider_filter": rows_after_insider,
        "final_counts_by_domain": final_by_domain_label,
        "raw_attack_technique_counts": _counter_to_sorted_dict(raw_attack_technique_counts),
        "raw_statement_type_counts": _counter_to_sorted_dict(raw_statement_type_counts),
        "raw_attack_stage_counts": _counter_to_sorted_dict(raw_attack_stage_counts),
        "raw_tamper_method_counts": _counter_to_sorted_dict(raw_tamper_method_counts),
        "insider_audit": insider_summary,
    }
    logger.info(
        "Loaded Superviz26-SQL test split: seen_test=%d, insider_flagged=%d, kept=%d",
        total_test_seen,
        insider_summary["total_insider_rows"],
        rows_after_insider,
    )
    return df, audit


def _extract_repo_owner_name(repo_url: str) -> tuple[str, str]:
    """Parse GitHub owner and repo name from an HTTPS GitHub URL."""
    parsed = urllib.parse.urlparse(repo_url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Cannot parse GitHub owner/repo from URL: {repo_url!r}")
    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    return owner, repo


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a local file streamed in 1 MB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_hard_negatives(
    raw_dir: Path,
    *,
    force: bool = False,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Path]:
    """Download all external hard-negative datasets into raw_dir/hard_negatives."""
    target_dir = Path(raw_dir) / "hard_negatives"
    target_dir.mkdir(parents=True, exist_ok=True)
    local_paths: dict[str, Path] = {}

    for filename, mirrors in HARD_NEGATIVE_URLS.items():
        dest_path = target_dir / filename
        if not force and dest_path.is_file() and dest_path.stat().st_size > 0:
            logger.info("Skipping existing %s (%d bytes)", dest_path, dest_path.stat().st_size)
            local_paths[filename] = dest_path
            continue

        last_err: Exception | None = None
        for mirror_url in mirrors:
            try:
                _stream_download_file(
                    mirror_url,
                    dest_path,
                    timeout=timeout,
                    max_retries=max_retries,
                    desc=f"hard_neg/{filename}",
                )
                local_paths[filename] = dest_path
                last_err = None
                break
            except RuntimeError as exc:
                last_err = exc
                logger.warning("Mirror failed for %s (%s): %s", filename, mirror_url, exc)
        if last_err is not None:
            raise RuntimeError(f"All mirrors failed for {filename}: {last_err}") from last_err

    return local_paths


def download_nitvob_assets(
    raw_dir: Path,
    *,
    force: bool = False,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict[str, Path]:
    """Download pinned nitvob/sqli-detector dataset & notebook into raw_dir/nitvob."""
    target_dir = Path(raw_dir) / "nitvob"
    target_dir.mkdir(parents=True, exist_ok=True)
    local_paths: dict[str, Path] = {}

    for filename, url in NITVOB_ASSET_URLS.items():
        dest_path = target_dir / filename
        if not force and dest_path.is_file() and dest_path.stat().st_size > 0:
            logger.info("Skipping existing %s (%d bytes)", dest_path, dest_path.stat().st_size)
            local_paths[filename] = dest_path
            continue
        _stream_download_file(
            url,
            dest_path,
            timeout=timeout,
            max_retries=max_retries,
            desc=f"nitvob/{filename}",
        )
        local_paths[filename] = dest_path

    return local_paths


def _get_external_baseline_cfg(cfg: Any) -> dict[str, Any]:
    """Extract external_baseline mapping from ProjectConfig or plain dict."""
    if cfg is None:
        return {}
    if hasattr(cfg, "data") and isinstance(cfg.data, dict):
        return dict(cfg.data.get("external_baseline") or {})
    if isinstance(cfg, dict):
        if "data" in cfg and isinstance(cfg["data"], dict):
            return dict(cfg["data"].get("external_baseline") or {})
        return dict(cfg.get("external_baseline") or {})
    return {}


def pin_external_versions(
    manifests_dir: Path,
    cfg: Any,
    *,
    raw_dir: Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Pin nitvob/sqli-detector commit SHA + Zenodo metadata to manifests/versions.json."""
    ext_cfg = _get_external_baseline_cfg(cfg)
    repo_url = str(ext_cfg.get("repo_url", _DEFAULT_NITVOB_REPO_URL))
    repro_label = str(ext_cfg.get("repro_label_if_no_weights", "B0_Nitvob_Repro"))
    owner, repo = _extract_repo_owner_name(repo_url)

    gh_headers = {"Accept": "application/vnd.github+json"}
    gh_source = "github_api"
    gh_error: str | None = None
    commit_sha = NITVOB_FALLBACK_SHA
    root_files: list[str] = []

    try:
        commit_data = _http_get_json(
            f"https://api.github.com/repos/{owner}/{repo}/commits/HEAD",
            timeout=timeout,
            headers=gh_headers,
        )
        fetched_sha = commit_data.get("sha")
        if fetched_sha:
            commit_sha = str(fetched_sha)
        else:
            gh_source = "pinned_fallback"
            gh_error = "GitHub commits/HEAD response missing 'sha'"

        contents_data = _http_get_json(
            f"https://api.github.com/repos/{owner}/{repo}/contents?ref={commit_sha}",
            timeout=timeout,
            headers=gh_headers,
        )
        if isinstance(contents_data, list):
            root_files = sorted(
                str(entry["name"])
                for entry in contents_data
                if isinstance(entry, dict) and "name" in entry
            )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        gh_source = "pinned_fallback"
        gh_error = str(exc)
        logger.warning(
            "GitHub API query failed for %s/%s (%s); using pinned fallback SHA %s",
            owner,
            repo,
            exc,
            NITVOB_FALLBACK_SHA,
        )

    weight_files = [
        name for name in root_files if name.lower().endswith(_WEIGHT_EXTENSIONS)
    ]
    pretrained_weights_hosted = len(weight_files) > 0
    effective_baseline_label = (
        "B0_Nitvob_OffShelf" if pretrained_weights_hosted else repro_label
    )

    zenodo_source = "zenodo_api"
    zenodo_error: str | None = None
    zenodo_files_list: list[dict[str, Any]] = []
    zenodo_title: str | None = None
    zenodo_doi: str | None = None
    try:
        meta = _http_get_json(ZENODO_API_URL, timeout=timeout)
        meta_inner = meta.get("metadata") or {}
        zenodo_title = meta_inner.get("title")
        zenodo_doi = meta.get("doi") or meta_inner.get("doi")
        parsed_files = _parse_zenodo_files(meta)
        for fname in sorted(parsed_files.keys()):
            info = parsed_files[fname]
            zenodo_files_list.append(
                {
                    "filename": fname,
                    "size_bytes": info["size"],
                    "checksum": info["checksum"],
                    "in_domain_csv_map": fname in DOMAIN_CSV_MAP.values(),
                }
            )
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        zenodo_source = "offline_fallback"
        zenodo_error = str(exc)
        logger.warning(
            "Zenodo API query failed for record %s (%s); recording offline fallback",
            ZENODO_RECORD_ID,
            exc,
        )

    local_external_assets: dict[str, dict[str, Any]] = {}
    if raw_dir is not None:
        raw_base = Path(raw_dir)
        for subdir in ("hard_negatives", "nitvob"):
            sub_path = raw_base / subdir
            if sub_path.is_dir():
                entries: dict[str, Any] = {}
                for fp in sorted(p for p in sub_path.iterdir() if p.is_file()):
                    entries[fp.name] = {
                        "size_bytes": int(fp.stat().st_size),
                        "sha256": _sha256_file(fp),
                    }
                if entries:
                    local_external_assets[subdir] = entries

    manifest: dict[str, Any] = {
        "spec_version": SPEC_VERSION,
        "pinned_at": utc_now_iso(),
        "external_baseline": {
            "repo_url": repo_url,
            "owner": owner,
            "repo": repo,
            "commit_sha": commit_sha,
            "source": gh_source,
            "error": gh_error,
            "root_files": root_files,
            "weight_files": weight_files,
            "pretrained_weights_hosted": pretrained_weights_hosted,
            "effective_baseline_label": effective_baseline_label,
        },
        "zenodo": {
            "record_id": ZENODO_RECORD_ID,
            "api_url": ZENODO_API_URL,
            "title": zenodo_title,
            "doi": zenodo_doi,
            "source": zenodo_source,
            "error": zenodo_error,
            "files": zenodo_files_list,
        },
        "local_external_assets": local_external_assets,
    }

    target_path = Path(manifests_dir) / "versions.json"
    atomic_write_json(target_path, manifest)
    logger.info(
        "Pinned external versions to %s (baseline=%s, sha=%s, source=%s)",
        target_path,
        effective_baseline_label,
        commit_sha[:12],
        gh_source,
    )
    return manifest


def _read_ag_news_csv_flexible(path: Path) -> pd.DataFrame:
    """Read headered or headerless 3-column AG News CSV into Title/Description columns."""
    raw = _read_csv_flexible(path)
    title_col = _find_first_column(list(raw.columns), ("Title", "title"))
    desc_col = _find_first_column(list(raw.columns), ("Description", "description"))
    text_col = _find_first_column(list(raw.columns), ("text", "Text", "sentence", "Sentence"))
    if title_col is not None or desc_col is not None or text_col is not None:
        return raw

    # Headerless AG News CSV format: class_index (1..4), Title, Description
    if len(raw.columns) == 3:
        first_vals = raw.iloc[:, 0].astype(str).str.strip()
        if len(first_vals) > 0 and bool(first_vals.isin(("1", "2", "3", "4")).all()):
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    return pd.read_csv(
                        path,
                        header=None,
                        names=["Class Index", "Title", "Description"],
                        dtype=str,
                        keep_default_na=False,
                        encoding=encoding,
                    )
                except UnicodeDecodeError:
                    continue
    return raw


def _read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read a third-party CSV trying UTF-8, UTF-8-BOM, then Latin-1."""
    last_err: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise UnicodeDecodeError(
        "multi", b"", 0, 1, f"Unable to decode {path}: {last_err}"
    )


def _find_first_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    """Return the first matching column name (exact first, then case-insensitive)."""
    for cand in candidates:
        if cand in columns:
            return cand
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _sample_rows(
    df: pd.DataFrame,
    n: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Deterministically sample up to n rows without replacement."""
    if n <= 0 or len(df) == 0:
        return df.iloc[0:0].copy()
    if len(df) <= n:
        return df.copy()
    idx = rng.choice(len(df), size=n, replace=False)
    idx.sort()
    return df.iloc[idx].copy()


def _make_hard_neg_frame(
    texts: list[str],
    *,
    stratum: str,
    source: str,
    domain: str,
    query_template_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Construct a standardized all-benign (label=0) hard-negative DataFrame."""
    n = len(texts)
    tids = query_template_ids if query_template_ids is not None else [""] * n
    return pd.DataFrame(
        {
            "user_inputs": texts,
            "label": np.zeros(n, dtype=np.int8),
            "stratum": [stratum] * n,
            "source": [source] * n,
            "domain": [domain] * n,
            "query_template_id": tids,
            "attack_id": [""] * n,
            "tamper_method": [""] * n,
            "attack_stage": [""] * n,
            "statement_type": [""] * n,
            "attack_technique": [""] * n,
            "attack_status": [""] * n,
            "split": ["hard_neg"] * n,
        }
    )


def _parse_csic2010_normal(path: Path) -> list[str]:
    """Parse CSIC 2010 normalTrafficTest.txt request targets and POST bodies.

    Applies ZERO regex or Aho-Corasick pre-filtering.
    """
    payloads: list[str] = []
    current_target: str | None = None
    in_body = False
    body_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_target, in_body, body_lines
        if current_target is not None:
            parsed = urllib.parse.urlsplit(current_target)
            target_val = (
                f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
            ).strip()
            if target_val:
                payloads.append(target_val)
            if body_lines:
                body = "\n".join(body_lines).strip()
                if body:
                    payloads.append(body)
        current_target = None
        in_body = False
        body_lines = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            match = _HTTP_REQ_LINE_RE.match(line)
            if match:
                _flush()
                current_target = match.group(2)
                in_body = False
                body_lines = []
                continue
            if current_target is None:
                continue
            if not in_body:
                if line == "":
                    in_body = True
            else:
                if line != "":
                    body_lines.append(line)
    _flush()
    return payloads


def _load_h1_xss(
    hn_dir: Path,
    target: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    candidates = sorted(
        p for p in hn_dir.rglob("*.csv") if "xss" in p.name.lower()
    ) if hn_dir.is_dir() else []

    frames: list[pd.DataFrame] = []
    used_files: list[str] = []
    for csv_path in candidates:
        raw = _read_csv_flexible(csv_path)
        text_col = _find_first_column(
            list(raw.columns),
            ("Sentence", "sentence", "payload", "Payload", "text", "Text", "query", "Query"),
        )
        label_col = _find_first_column(list(raw.columns), ("Label", "label"))
        if text_col is None or label_col is None:
            logger.warning("Skipping XSS candidate %s: missing text/label columns", csv_path)
            continue
        is_xss = raw[label_col].astype(str).str.strip() == "1"
        texts = raw.loc[is_xss, text_col].astype(str).str.strip()
        texts = texts[texts != ""]
        if len(texts) > 0:
            frames.append(
                _make_hard_neg_frame(
                    texts.tolist(),
                    stratum="H1_xss",
                    source=csv_path.name,
                    domain="EXT_XSS",
                )
            )
            used_files.append(csv_path.name)

    if not frames:
        return None, {
            "available": 0,
            "sampled": 0,
            "target": target,
            "files_used": [],
            "status": "missing_external",
        }

    combined = pd.concat(frames, ignore_index=True)
    sampled = _sample_rows(combined, target, rng)
    return sampled, {
        "available": int(len(combined)),
        "sampled": int(len(sampled)),
        "target": target,
        "files_used": used_files,
        "status": "complete" if len(sampled) >= target else "partial",
    }


def _load_h2_http(
    hn_dir: Path,
    target: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    csic_target = target // 2
    hp_target = target - csic_target

    csic_candidates = sorted(
        p for p in hn_dir.rglob("*.txt") if p.name.lower() == "normaltraffictest.txt"
    ) if hn_dir.is_dir() else []
    hp_candidates = sorted(
        p
        for p in hn_dir.rglob("*.csv")
        if ("http" in p.name.lower() or "param" in p.name.lower())
        and "xss" not in p.name.lower()
        and "ag_news" not in p.name.lower()
        and "agnews" not in p.name.lower()
    ) if hn_dir.is_dir() else []

    csic_payloads: list[str] = []
    csic_files: list[str] = []
    for path in csic_candidates:
        parsed = _parse_csic2010_normal(path)
        if parsed:
            csic_payloads.extend(parsed)
            csic_files.append(path.name)

    hp_payloads: list[str] = []
    hp_files: list[str] = []
    for path in hp_candidates:
        raw = _read_csv_flexible(path)
        text_col = _find_first_column(
            list(raw.columns),
            ("payload", "Payload", "param", "query", "text", "Text", "Sentence", "sentence"),
        )
        if text_col is None:
            logger.warning("Skipping HTTPParams candidate %s: missing payload column", path)
            continue
        label_col = _find_first_column(list(raw.columns), ("label", "Label"))
        attack_type_col = _find_first_column(
            list(raw.columns), ("attack_type", "attack", "type")
        )
        benign_mask = pd.Series(False, index=raw.index, dtype=bool)
        if label_col is not None:
            benign_mask |= raw[label_col].astype(str).str.strip() == "0"
        if attack_type_col is not None:
            benign_mask |= raw[attack_type_col].astype(str).str.strip().str.lower() == "norm"
        if label_col is None and attack_type_col is None:
            logger.warning(
                "Skipping HTTPParams candidate %s: missing label/attack_type column", path
            )
            continue
        texts = raw.loc[benign_mask, text_col].astype(str).str.strip()
        texts = texts[texts != ""]
        if len(texts) > 0:
            hp_payloads.extend(texts.tolist())
            hp_files.append(path.name)

    sub_frames: list[pd.DataFrame] = []
    csic_sampled_n = 0
    hp_sampled_n = 0

    if csic_payloads:
        csic_df = _make_hard_neg_frame(
            csic_payloads,
            stratum="H2_http",
            source="csic2010_normalTrafficTest",
            domain="EXT_HTTP_CSIC2010",
        )
        csic_sample = _sample_rows(csic_df, csic_target, rng)
        csic_sampled_n = int(len(csic_sample))
        sub_frames.append(csic_sample)

    if hp_payloads:
        hp_df = _make_hard_neg_frame(
            hp_payloads,
            stratum="H2_http",
            source="httpparams2015_benign",
            domain="EXT_HTTP_PARAMS2015",
        )
        hp_sample = _sample_rows(hp_df, hp_target, rng)
        hp_sampled_n = int(len(hp_sample))
        sub_frames.append(hp_sample)

    if not sub_frames:
        return None, {
            "available": 0,
            "sampled": 0,
            "target": target,
            "csic2010": {"available": 0, "sampled": 0, "target": csic_target, "files": []},
            "httpparams2015": {"available": 0, "sampled": 0, "target": hp_target, "files": []},
            "status": "missing_external",
        }

    combined = pd.concat(sub_frames, ignore_index=True)
    status = "complete" if len(combined) >= target else "partial"
    return combined, {
        "available": len(csic_payloads) + len(hp_payloads),
        "sampled": int(len(combined)),
        "target": target,
        "csic2010": {
            "available": len(csic_payloads),
            "sampled": csic_sampled_n,
            "target": csic_target,
            "files": csic_files,
        },
        "httpparams2015": {
            "available": len(hp_payloads),
            "sampled": hp_sampled_n,
            "target": hp_target,
            "files": hp_files,
        },
        "status": status,
    }


def _load_h3_english(
    hn_dir: Path,
    domain_a_ben_3_df: pd.DataFrame | None,
    target: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    a_avail = 0
    a_sampled = 0

    if domain_a_ben_3_df is not None and len(domain_a_ben_3_df) > 0:
        a_df = domain_a_ben_3_df
        if "label" in a_df.columns:
            a_df = a_df.loc[~_series_is_malicious(a_df["label"])]
        text_col = (
            "user_inputs"
            if "user_inputs" in a_df.columns
            else ("x_raw" if "x_raw" in a_df.columns else None)
        )
        if text_col is not None and len(a_df) > 0:
            raw_texts = a_df[text_col].astype(str)
            matches = raw_texts.str.contains(_SQL_HOMONYM_RE, regex=True, na=False)
            matched_df = a_df.loc[matches]
            a_avail = int(len(matched_df))
            if a_avail > 0:
                tids = (
                    matched_df["query_template_id"].astype(str).tolist()
                    if "query_template_id" in matched_df.columns
                    else None
                )
                h3_a = _make_hard_neg_frame(
                    matched_df[text_col].astype(str).tolist(),
                    stratum="H3_english",
                    source="A_ben_3",
                    domain="A_OurAirports",
                    query_template_ids=tids,
                )
                h3_a_sample = _sample_rows(h3_a, target, rng)
                a_sampled = int(len(h3_a_sample))
                frames.append(h3_a_sample)

    remaining = max(0, target - a_sampled)
    ag_avail = 0
    ag_sampled = 0
    ag_files: list[str] = []

    if remaining > 0 and hn_dir.is_dir():
        ag_candidates = sorted(
            p
            for p in hn_dir.rglob("*.csv")
            if any(tok in p.name.lower() for tok in ("ag_news", "agnews", "ag-news"))
        )
        # Prefer explicit test split CSVs first.
        ag_candidates.sort(key=lambda p: (0 if "test" in p.name.lower() else 1, p.name.lower()))

        ag_texts: list[str] = []
        for path in ag_candidates:
            raw = _read_ag_news_csv_flexible(path)
            title_col = _find_first_column(list(raw.columns), ("Title", "title"))
            desc_col = _find_first_column(list(raw.columns), ("Description", "description"))
            text_col = _find_first_column(
                list(raw.columns), ("text", "Text", "sentence", "Sentence")
            )
            if title_col is not None and desc_col is not None:
                series = (
                    raw[title_col].astype(str).str.strip()
                    + " "
                    + raw[desc_col].astype(str).str.strip()
                ).str.strip()
            elif text_col is not None:
                series = raw[text_col].astype(str).str.strip()
            else:
                logger.warning("Skipping AG News candidate %s: missing text columns", path)
                continue
            matches = series.str.contains(_SQL_HOMONYM_RE, regex=True, na=False)
            filtered = series.loc[matches]
            filtered = filtered[filtered != ""]
            if len(filtered) > 0:
                ag_texts.extend(filtered.tolist())
                ag_files.append(path.name)

        ag_avail = len(ag_texts)
        if ag_avail > 0:
            h3_ag = _make_hard_neg_frame(
                ag_texts,
                stratum="H3_english",
                source="ag_news_test",
                domain="EXT_AG_NEWS",
            )
            h3_ag_sample = _sample_rows(h3_ag, remaining, rng)
            ag_sampled = int(len(h3_ag_sample))
            frames.append(h3_ag_sample)

    if not frames:
        return None, {
            "available": 0,
            "sampled": 0,
            "target": target,
            "domain_a_ben_3": {"available": a_avail, "sampled": a_sampled},
            "ag_news_test": {"available": ag_avail, "sampled": ag_sampled, "files": ag_files},
            "status": "missing_external",
        }

    combined = pd.concat(frames, ignore_index=True)
    return combined, {
        "available": a_avail + ag_avail,
        "sampled": int(len(combined)),
        "target": target,
        "domain_a_ben_3": {"available": a_avail, "sampled": a_sampled},
        "ag_news_test": {"available": ag_avail, "sampled": ag_sampled, "files": ag_files},
        "status": "complete" if len(combined) >= target else "partial",
    }


def load_hard_negatives(
    raw_dir: Path,
    domain_a_ben_3_df: pd.DataFrame | None = None,
    *,
    seed: int = 42,
    target_per_stratum: int = 1000,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load real zero-shot hard-negative strata (H1 XSS, H2 HTTP, H3 SQL-adjacent English).

    Never fabricates synthetic rows if external files are absent.
    """
    hn_dir = Path(raw_dir) / "hard_negatives"
    rng = np.random.default_rng(seed)

    h1_df, h1_audit = _load_h1_xss(hn_dir, target_per_stratum, rng)
    h2_df, h2_audit = _load_h2_http(hn_dir, target_per_stratum, rng)
    h3_df, h3_audit = _load_h3_english(hn_dir, domain_a_ben_3_df, target_per_stratum, rng)

    frames = [f for f in (h1_df, h2_df, h3_df) if f is not None and len(f) > 0]
    strata_audit = {
        "H1_xss": h1_audit,
        "H2_http": h2_audit,
        "H3_english": h3_audit,
    }

    expected_paths = {
        "H1_xss": str(hn_dir / "*xss*.csv"),
        "H2_http_csic2010": str(hn_dir / "normalTrafficTest.txt"),
        "H2_http_params2015": str(hn_dir / "*httpparams*.csv"),
        "H3_ag_news_test": str(hn_dir / "*ag_news*test*.csv"),
    }

    missing_strata = [name for name, info in strata_audit.items() if info["status"] != "complete"]
    missing_files: list[str] = []
    if not h1_audit["files_used"]:
        missing_files.append("data/raw/hard_negatives/*xss*.csv (Label==1)")
    if not h2_audit["csic2010"]["files"]:
        missing_files.append("data/raw/hard_negatives/normalTrafficTest.txt (CSIC 2010)")
    if not h2_audit["httpparams2015"]["files"]:
        missing_files.append(
            "data/raw/hard_negatives/*httpparams*.csv (label==0 / attack_type=='norm')"
        )
    if h3_audit["sampled"] < target_per_stratum and not h3_audit["ag_news_test"]["files"]:
        missing_files.append("data/raw/hard_negatives/*ag_news*test*.csv (AG News test split)")

    if not frames:
        status = "missing_all"
        combined_df: pd.DataFrame | None = None
        total_rows = 0
    else:
        combined_df = pd.concat(frames, ignore_index=True)
        combined_df["label"] = combined_df["label"].astype(np.int8)
        assert bool((combined_df["label"] == 0).all()), "Hard negatives must strictly have label=0"
        total_rows = int(len(combined_df))
        status = "complete" if not missing_strata else "partial_missing_external"

    audit: dict[str, Any] = {
        "status": status,
        "seed": int(seed),
        "target_per_stratum": int(target_per_stratum),
        "total_rows": total_rows,
        "hard_negatives_dir": str(hn_dir),
        "strata": strata_audit,
        "missing_strata": missing_strata,
        "missing_files": missing_files,
        "expected_paths": expected_paths,
        "synthetic_rows_created": 0,
    }
    return combined_df, audit


__all__ = [
    "DOMAIN_CSV_MAP",
    "HARD_NEGATIVE_URLS",
    "NITVOB_ASSET_URLS",
    "NITVOB_FALLBACK_SHA",
    "SUPERVIZ26_USECOLS",
    "ZENODO_API_URL",
    "ZENODO_RECORD_ID",
    "audit_insider_rows",
    "download_hard_negatives",
    "download_nitvob_assets",
    "download_superviz26",
    "load_hard_negatives",
    "load_superviz26_test_split",
    "pin_external_versions",
]
