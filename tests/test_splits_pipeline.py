"""Integration and unit tests for Step 1 hygiene, splits, LOFO, CLI, and hard negatives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from sqli_fusion.cli import main as cli_main
from sqli_fusion.config import ProjectConfig, load_config
from sqli_fusion.data import ingest as ing
from sqli_fusion.data import preprocess as pp
from sqli_fusion.data import splits as sp

ALL_DOMAINS = (
    "A_OurAirports",
    "B_Sakila",
    "C_AdventureWorks",
    "D_OracleHR",
)


def _make_canon_row(
    x_raw: str,
    *,
    domain: str = "B_Sakila",
    label: int = 1,
    query_template_id: str = "B_T01",
    attack_id: str = "atk_1",
    attack_technique: str = "boolean",
    attack_stage: str = "exploit",
    attack_status: str = "success",
    statement_type: str = "select",
    tamper_method: str = "none",
) -> dict[str, Any]:
    rec = pp.canonicalize_payload(x_raw)
    return {
        "domain": domain,
        "label": label,
        "x_raw": x_raw,
        "x_norm": rec.x_norm,
        "norm_hash": rec.norm_hash,
        "decode_depth": rec.decode_depth,
        "query_template_id": query_template_id,
        "attack_id": attack_id,
        "attack_technique": attack_technique,
        "attack_stage": attack_stage,
        "attack_status": attack_status,
        "statement_type": statement_type,
        "tamper_method": tamper_method,
    }


def _write_synthetic_superviz_csvs(
    raw_dir: Path,
    cfg: ProjectConfig,
) -> dict[str, Any]:
    """Create realistic synthetic a-a.csv..d-d.csv exercising every hygiene rule."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 14 shared administrative templates present across all 4 domains
    admin_tids = [f"ADM_{i:02d}" for i in range(1, 15)]

    # Exact non-admin template counts matching configs/data.yaml
    dom_template_counts = {
        "A_OurAirports": int(cfg.data["domains"]["A_OurAirports"]["total"]),
        "B_Sakila": int(cfg.data["domains"]["B_Sakila"]["total"]),
        "C_AdventureWorks": int(cfg.data["domains"]["C_AdventureWorks"]["total"]),
        "D_OracleHR": int(cfg.data["domains"]["D_OracleHR"]["total"]),
    }

    # Include >=3 tampers per family F1..F4 so T_train, T_val, T_test_unseen are all non-empty
    family_tampers: dict[str, list[str]] = {
        "F1_whitespace": ["space2comment", "space2plus", "space2hash", "multiplespaces"],
        "F2_comments": ["randomcomments", "versionedkeywords", "versionedmorekeywords"],
        "F3_encoding": ["charencode", "chardoubleencode", "percentage"],
        "F4_syntax_rewrite": ["equaltolike", "between", "greatest"],
        "F5_case_or_none": ["none", "uppercase", "randomcase"],
    }
    all_attack_tampers = [t for members in family_tampers.values() for t in members]

    tamper_payload_fn = {
        "none": lambda tag: f"1' OR 1=1 -- {tag}",
        "uppercase": lambda tag: f"1' OR 1=1 UNION SELECT {tag}",
        "randomcase": lambda tag: f"1' oR 1=1 uNiOn sElEcT {tag}",
        "multiplespaces": lambda tag: f"1'   OR   1=1   -- {tag}",
        "space2comment": lambda tag: f"1'/**/OR/**/1=1--/**/{tag}",
        "space2plus": lambda tag: f"1'+OR+1=1+--+{tag}",
        "space2hash": lambda tag: f"1'#x\nOR#x\n1=1-- {tag}",
        "randomcomments": lambda tag: f"1' UN/**/ION SE/**/LECT {tag}",
        "versionedkeywords": lambda tag: f"1' /*!50000UNION*/ /*!50000SELECT*/ {tag}",
        "versionedmorekeywords": lambda tag: f"1' /*!UNION*/ /*!SELECT*/ {tag}",
        "charencode": lambda tag: f"%31%27%20%4F%52%201%3D1%20--%20{tag}",
        "chardoubleencode": lambda tag: f"%2531%2527%2520%254F%2552%25201%253D1%2520--%2520{tag}",
        "percentage": lambda tag: f"%1%'% %O%R% 1=1 -- {tag}",
        "equaltolike": lambda tag: f"1' OR 1 LIKE 1 -- {tag}",
        "between": lambda tag: f"1' OR 1 BETWEEN 1 AND 2 -- {tag}",
        "greatest": lambda tag: f"1' OR GREATEST(1,2)=2 -- {tag}",
    }

    expected_train_rows = 0
    expected_insider_rows = 0
    expected_collision_payload = "COLLISION_SHARED_INPUT_42"

    for dom_idx, dom in enumerate(ALL_DOMAINS):
        prefix = dom.split("_", 1)[0]
        rows: list[dict[str, Any]] = []
        csv_path = raw_dir / ing.DOMAIN_CSV_MAP[dom]
        n_tmpls = dom_template_counts[dom]
        non_admin_tids = [f"{prefix}_T{i:02d}" for i in range(1, n_tmpls + 1)]

        # 1. Rows from split="train" (MUST be dropped at ingestion)
        for i in range(4):
            rows.append(
                {
                    "label": "0" if i % 2 == 0 else "1",
                    "user_inputs": f"TRAIN_ONLY_{prefix}_{i}",
                    "full_query": f"SELECT * FROM train_secret WHERE x='{prefix}_{i}'",
                    "attack_stage": "none" if i % 2 == 0 else "exploit",
                    "tamper_method": "" if i % 2 == 0 else "space2comment",
                    "attack_status": "" if i % 2 == 0 else "success",
                    "statement_type": "select",
                    "query_template_id": non_admin_tids[0],
                    "attack_id": "" if i % 2 == 0 else f"train_atk_{prefix}_{i}",
                    "attack_technique": "" if i % 2 == 0 else "boolean",
                    "split": "train",
                }
            )
            expected_train_rows += 1

        # 2. Insider attack rows in split="test" (MUST be excluded across ALL 4 insider rules)
        rows.append(
            {
                "label": "1",
                "user_inputs": f"INSIDER_{prefix}_0",
                "full_query": f"SELECT * FROM insider_secret_{prefix}_0",
                "attack_stage": "insider",
                "tamper_method": "none",
                "attack_status": "success",
                "statement_type": "select",
                "query_template_id": non_admin_tids[0],
                "attack_id": f"insider_atk_{prefix}_0",
                "attack_technique": "insider",
                "split": "test",
            }
        )
        rows.append(
            {
                "label": "1",
                "user_inputs": f"INSIDER_{prefix}_1",
                "full_query": f"SELECT * FROM insider_secret_{prefix}_1",
                "attack_stage": "exploit",
                "tamper_method": "none",
                "attack_status": "success",
                "statement_type": "internal",
                "query_template_id": non_admin_tids[0],
                "attack_id": f"internal_atk_{prefix}_1",
                "attack_technique": "direct_db",
                "split": "test",
            }
        )
        expected_insider_rows += 2

        # 3. 14 shared admin templates across all 4 domains (MUST be excluded)
        for a_tid in admin_tids:
            rows.append(
                {
                    "label": "0",
                    "user_inputs": f"admin_val_{prefix}_{a_tid}",
                    "full_query": f"SHOW STATUS -- {prefix}_{a_tid}",
                    "attack_stage": "",
                    "tamper_method": "",
                    "attack_status": "",
                    "statement_type": "admin",
                    "query_template_id": a_tid,
                    "attack_id": "",
                    "attack_technique": "",
                    "split": "test",
                }
            )

        # 4. Cross-label norm_hash collision (label=0 in B/A, label=1 in C/D)
        rows.append(
            {
                "label": "0" if dom_idx % 2 == 0 else "1",
                "user_inputs": (
                    expected_collision_payload
                    if dom_idx % 2 == 0
                    else expected_collision_payload.lower()
                ),
                "full_query": f"SELECT * FROM collision_tbl_{prefix}",
                "attack_stage": "" if dom_idx % 2 == 0 else "exploit",
                "tamper_method": "" if dom_idx % 2 == 0 else "none",
                "attack_status": "" if dom_idx % 2 == 0 else "success",
                "statement_type": "select",
                "query_template_id": non_admin_tids[1],
                "attack_id": "" if dom_idx % 2 == 0 else f"col_atk_{prefix}",
                "attack_technique": "" if dom_idx % 2 == 0 else "boolean",
                "split": "test",
            }
        )

        # 5. Distinct benign rows on every non-admin template (including SQL-homonym words for H3)
        for t_idx, tid in enumerate(non_admin_tids):
            for k in range(3):
                val = (
                    f"order from {prefix} {tid} item {k}"
                    if (dom == "A_OurAirports" and k == 0)
                    else f"benign_{prefix}_{tid}_{k}"
                )
                rows.append(
                    {
                        "label": "0",
                        "user_inputs": val,
                        "full_query": f"SELECT * FROM t_{prefix} WHERE id='{val}'",
                        "attack_stage": "",
                        "tamper_method": "",
                        "attack_status": "",
                        "statement_type": "select",
                        "query_template_id": tid,
                        "attack_id": "",
                        "attack_technique": "",
                        "split": "test",
                    }
                )

        # 6. Attack rows across every non-admin template & tamper family
        # Include a shared multi-template attack_id spanning buckets on source domains
        shared_aid = f"shared_multi_atk_{prefix}"
        for t_idx, tid in enumerate(non_admin_tids):
            for tm_idx, tamper in enumerate(all_attack_tampers):
                tag = f"{prefix}_{t_idx}_{tm_idx}"
                # First 3 templates share one multi-template attack_id; others have unique IDs
                if t_idx < 3 and tm_idx % 4 == 0:
                    aid = shared_aid
                else:
                    aid = f"atk_{prefix}_{t_idx}_{tamper}"
                rows.append(
                    {
                        "label": "1",
                        "user_inputs": tamper_payload_fn[tamper](tag),
                        "full_query": f"SELECT * FROM atk_{prefix} WHERE q='{tag}'",
                        "attack_stage": "exploit",
                        "tamper_method": tamper,
                        "attack_status": "success",
                        "statement_type": "select",
                        "query_template_id": tid,
                        "attack_id": aid,
                        "attack_technique": "boolean" if tm_idx % 2 == 0 else "union",
                        "split": "test",
                    }
                )

        # Add one short suspicious attack row per domain for suspicious_attack_audit.csv
        rows.append(
            {
                "label": "1",
                "user_inputs": f"plainword{prefix}",
                "full_query": f"SELECT * FROM susp_{prefix}",
                "attack_stage": "exploit",
                "tamper_method": "none",
                "attack_status": "success",
                "statement_type": "select",
                "query_template_id": non_admin_tids[2],
                "attack_id": f"susp_atk_{prefix}",
                "attack_technique": "other",
                "split": "test",
            }
        )

        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")

    return {
        "admin_tids": set(admin_tids),
        "train_rows_injected": expected_train_rows,
        "insider_rows_injected": expected_insider_rows,
        "collision_payload": expected_collision_payload,
        "family_tampers": family_tampers,
    }


def test_purge_cross_label_conflicts_drops_both_labels() -> None:
    df = pd.DataFrame(
        [
            {"domain": "B_Sakila", "label": 0, "x_norm": "alpha", "norm_hash": "h_same_dom"},
            {"domain": "B_Sakila", "label": 1, "x_norm": "alpha", "norm_hash": "h_same_dom"},
            {"domain": "C_AdventureWorks", "label": 0, "x_norm": "beta", "norm_hash": "h_xdom"},
            {"domain": "A_OurAirports", "label": 1, "x_norm": "beta", "norm_hash": "h_xdom"},
            {"domain": "D_OracleHR", "label": 1, "x_norm": "beta", "norm_hash": "h_xdom"},
            {"domain": "B_Sakila", "label": 0, "x_norm": "clean_b", "norm_hash": "h_b_only"},
            {
                "domain": "C_AdventureWorks",
                "label": 1,
                "x_norm": "clean_a",
                "norm_hash": "h_a_only",
            },
        ]
    )

    clean_df, audit = sp.purge_cross_label_conflicts(df)

    assert set(clean_df["norm_hash"]) == {"h_b_only", "h_a_only"}
    assert len(clean_df) == 2
    assert audit["conflicting_norm_hashes"] == 2
    assert audit["purged_rows_total"] == 5
    assert audit["purged_rows_benign"] == 2
    assert audit["purged_rows_malicious"] == 3
    assert audit["remaining_rows"] == 2
    assert set(audit["sample_conflicting_x_norm"]) == {"alpha", "beta"}

    with pytest.raises(KeyError, match="norm_hash"):
        sp.purge_cross_label_conflicts(pd.DataFrame([{"label": 0}]))


def test_exclude_shared_admin_templates_zero_cross_domain_overlap() -> None:
    df = pd.DataFrame(
        [
            # Reason 1: statement_type == "admin" on non-admin-named template
            {
                "domain": "B_Sakila",
                "query_template_id": "Q_STMT_ONLY",
                "statement_type": "admin",
            },
            # Reason 2: verbatim shared query_template_id across domains (statement_type != admin)
            {
                "domain": "A_OurAirports",
                "query_template_id": "Q_SHARED_XDOM",
                "statement_type": "select",
            },
            {
                "domain": "C_AdventureWorks",
                "query_template_id": "Q_SHARED_XDOM",
                "statement_type": "select",
            },
            # Reason 3: ADM / admin name pattern
            {
                "domain": "D_OracleHR",
                "query_template_id": "ADM_01",
                "statement_type": "select",
            },
            {
                "domain": "B_Sakila",
                "query_template_id": "q-admin-2",
                "statement_type": "select",
            },
            # Unique valid templates across all 4 domains (including benign "adm" substring)
            {"domain": "A_OurAirports", "query_template_id": "A_01", "statement_type": "select"},
            {"domain": "B_Sakila", "query_template_id": "B_01", "statement_type": "select"},
            {
                "domain": "C_AdventureWorks",
                "query_template_id": "badminton_01",
                "statement_type": "select",
            },
            {"domain": "D_OracleHR", "query_template_id": "D_01", "statement_type": "select"},
        ]
    )

    clean_df, audit = sp.exclude_shared_admin_templates(df, expected_shared=4)

    assert audit["removed_template_count"] == 4
    assert audit["removed_by_reason"]["statement_type_admin"] == ["Q_STMT_ONLY"]
    assert audit["removed_by_reason"]["cross_domain_shared"] == ["Q_SHARED_XDOM"]
    assert sorted(audit["removed_by_reason"]["name_match"]) == ["ADM_01", "q-admin-2"]
    assert audit["removed_rows"] == 5
    assert audit["remaining_rows"] == 4
    assert "badminton_01" in set(clean_df["query_template_id"])

    # Assert 0% pairwise template overlap across all 4 domains
    per_dom = {
        dom: set(grp["query_template_id"]) for dom, grp in clean_df.groupby("domain")
    }
    assert set(per_dom.keys()) == set(ALL_DOMAINS)
    dom_list = sorted(per_dom.keys())
    for i, d1 in enumerate(dom_list):
        for d2 in dom_list[i + 1 :]:
            assert len(per_dom[d1] & per_dom[d2]) == 0


def test_exact_template_allocations_and_cap_relaxation() -> None:
    exact_cases = [
        ("B", 43, {"train": 28, "val": 6, "test": 9}),
        ("C", 62, {"train": 40, "val": 9, "test": 13}),
        ("D", 32, {"train": 20, "val": 5, "test": 7}),
        ("A", 51, {"A_ben_1": 22, "A_ben_2": 22, "A_ben_3": 7}),
    ]
    for prefix, total, targets in exact_cases:
        tids = [f"{prefix}_T{i:02d}" for i in range(total)]
        parts1, meta1 = sp._allocate_templates_exact(tids, targets, seed=42)
        parts2, _ = sp._allocate_templates_exact(tids, targets, seed=42)
        assert meta1["exact_config_match"] is True
        assert meta1["actual_counts"] == targets
        assert parts1 == parts2
        union = set().union(*parts1.values())
        assert union == set(tids)
        assert sum(len(v) for v in parts1.values()) == total

    # Proportional fallback when actual template count != expected sum
    small_tids = [f"S_T{i:02d}" for i in range(20)]
    fb_parts, fb_meta = sp._allocate_templates_exact(
        small_tids, {"train": 28, "val": 6, "test": 9}, seed=42
    )
    assert fb_meta["exact_config_match"] is False
    assert fb_meta["actual_total"] == 20
    assert all(len(v) >= 1 for v in fb_parts.values())
    assert sum(len(v) for v in fb_parts.values()) == 20

    # Cap-relaxation schedule ordering
    assert sp._cap_schedule([50, 100, None], [400, 800, None], is_attack=False) == [
        (None, 400),
        (None, 800),
        (None, None),
    ]
    assert sp._cap_schedule([50, 100, None], [400, 800, None], is_attack=True) == [
        (50, 400),
        (100, 400),
        (None, 400),
        (None, 800),
        (None, None),
    ]

    # Benign cell cap relaxation: 400 -> 800 -> None
    ben_cell = pd.DataFrame(
        [
            {
                "domain": "B_Sakila",
                "label": 0,
                "query_template_id": "SINGLE_T",
                "attack_id": "",
                "norm_hash": f"h_{i:04d}",
                "x_raw": f"val_{i}",
            }
            for i in range(950)
        ]
    )
    s_800, info_800 = sp._sample_cell_with_cap_hierarchy(
        ben_cell,
        450,
        is_attack=False,
        attack_id_caps=[50, 100, None],
        template_id_caps=[400, 800, None],
        seed=42,
    )
    assert s_800 is not None and len(s_800) == 450
    assert info_800["cap_level_index"] == 1
    assert info_800["template_id_cap"] == 800

    s_none, info_none = sp._sample_cell_with_cap_hierarchy(
        ben_cell,
        850,
        is_attack=False,
        attack_id_caps=[50, 100, None],
        template_id_caps=[400, 800, None],
        seed=42,
    )
    assert s_none is not None and len(s_none) == 850
    assert info_none["cap_level_index"] == 2
    assert info_none["template_id_cap"] is None

    # Attack cell cap relaxation: attack_id_cap 50 -> 100 -> None
    atk_cell = pd.DataFrame(
        [
            {
                "domain": "B_Sakila",
                "label": 1,
                "query_template_id": "SINGLE_T",
                "attack_id": "SINGLE_ATK",
                "tamper_method": "none",
                "norm_hash": f"ah_{i:04d}",
                "x_raw": f"atk_{i}",
            }
            for i in range(130)
        ]
    )
    a_100, ainfo_100 = sp._sample_cell_with_cap_hierarchy(
        atk_cell,
        80,
        is_attack=True,
        attack_id_caps=[50, 100, None],
        template_id_caps=[400, 800, None],
        seed=42,
    )
    assert a_100 is not None and len(a_100) == 80
    assert ainfo_100["cap_level_index"] == 1
    assert ainfo_100["attack_id_cap"] == 100
    assert ainfo_100["template_id_cap"] == 400


def test_export_suspicious_attack_audit(tmp_path: Path) -> None:
    rows = [
        # Should be captured (label=1, len<=25, no SQL metachar, no core keyword)
        _make_canon_row("hello", label=1, domain="B_Sakila", attack_technique="other"),
        _make_canon_row("alice smith", label=1, domain="C_AdventureWorks", attack_technique="t1"),
        _make_canon_row("12345", label=1, domain="D_OracleHR", attack_technique="t2"),
        _make_canon_row("john_doe", label=1, domain="A_OurAirports", attack_technique="t3"),
        # Should be excluded: true SQLi metacharacters / keywords
        _make_canon_row("' OR 1=1--", label=1, domain="B_Sakila", attack_technique="boolean"),
        _make_canon_row("UNION SELECT 1", label=1, domain="C_AdventureWorks", attack_technique="u"),
        _make_canon_row("select version", label=1, domain="D_OracleHR", attack_technique="err"),
        _make_canon_row("a=b", label=1, domain="B_Sakila", attack_technique="boolean"),
        # Should be excluded: longer than max_len=25
        _make_canon_row("plainwords" * 4, label=1, domain="B_Sakila", attack_technique="other"),
        # Should be excluded: benign label=0
        _make_canon_row("benign", label=0, domain="B_Sakila", attack_technique=""),
    ]
    df = pd.DataFrame(rows)
    out_csv = tmp_path / "suspicious_attack_audit.csv"

    summary = sp.export_suspicious_attack_audit(df, out_csv, n=200, max_len=25, seed=42)
    assert out_csv.is_file()
    out_df = pd.read_csv(out_csv)

    assert list(out_df.columns) == list(sp.SUSPICIOUS_AUDIT_COLUMNS)
    assert set(out_df["x_raw"]) == {"hello", "alice smith", "12345", "john_doe"}
    assert summary["total_attacks"] == 9
    assert summary["total_suspicious_rows"] == 4
    assert summary["exported_rows"] == 4
    assert summary["suspicious_rate"] == pytest.approx(4 / 9)

    # Stratified cap when n < total_suspicious
    cap_csv = tmp_path / "suspicious_capped.csv"
    cap_summary = sp.export_suspicious_attack_audit(df, cap_csv, n=2, max_len=25, seed=42)
    assert cap_summary["exported_rows"] == 2
    assert len(pd.read_csv(cap_csv)) == 2


def test_audit_trivial_tampers_precision_and_recall() -> None:
    expected_trivial = {
        "uppercase": "1' UNION SELECT PASSWORD FROM USERS",
        "lowercase": "1' union select password from users",
        "randomcase": "1' uNiOn sElEcT pAsSwOrD fRoM uSeRs",
        "multiplespaces": "1'   union   select   password   from   users",
        "charencode": "%31%27%20%75%6e%69%6f%6e%20%73%65%6c%65%63%74%20%31",
        "chardoubleencode": (
            "%2531%2527%2520%2575%256e%2569%256f%256e%2520"
            "%2573%2565%256c%2565%2563%2574%2520%2531"
        ),
        "space2randomblank": "1'\tunion\nselect\fpassword\vfrom\x0busers",
    }
    expected_nontrivial = {
        "space2comment": "1'/**/union/**/select/**/password/**/from/**/users",
        "randomcomments": "1' un/**/ion sel/**/ect pass/**/word",
        "versionedkeywords": "1' /*!50000union*/ /*!50000select*/ password",
        "percentage": "%1%'% %u%n%i%o%n% %s%e%l%e%c%t% 1",
        "between": "1' or 1 between 1 and 2 --",
        "equaltolike": "1' or 1 like 1 --",
        "space2plus": "1'+union+select+password+from+users",
        "space2hash": "1'#abc\nunion#def\nselect password",
        "unionalltounion": "1' UNION SELECT 1, 'abc' --",
    }

    rows = [
        _make_canon_row("1' union select password from users", tamper_method="none"),
    ]
    for tamper, payload in expected_trivial.items():
        rows.append(_make_canon_row(payload, tamper_method=tamper))
    for tamper, payload in expected_nontrivial.items():
        rows.append(_make_canon_row(payload, tamper_method=tamper))

    df = pd.DataFrame(rows)
    result = sp.audit_trivial_tampers(df, threshold=0.80)

    assert set(expected_trivial.keys()) <= set(result["trivial_tampers"])
    assert set(expected_nontrivial.keys()) <= set(result["non_trivial_tampers"])
    assert set(result["trivial_tampers"]).isdisjoint(set(result["non_trivial_tampers"]))

    for tamper in expected_trivial:
        assert result["per_tamper"][tamper]["trivial_rfc_canonicalized"] is True
        assert result["per_tamper"][tamper]["erasure_rate"] >= 0.80
    for tamper in expected_nontrivial:
        assert result["per_tamper"][tamper]["trivial_rfc_canonicalized"] is False
        assert result["per_tamper"][tamper]["erasure_rate"] < 0.80


def test_end_to_end_audit_pipeline_and_gate1_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    manifests_dir = tmp_path / "manifests"
    artifacts_dir = tmp_path / "artifacts"
    results_dir = tmp_path / "results"

    monkeypatch.setenv("SQLI_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SQLI_MANIFESTS_DIR", str(manifests_dir))
    monkeypatch.setenv("SQLI_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("SQLI_RESULTS_DIR", str(results_dir))

    cfg = load_config()
    assert cfg.paths.raw_data_dir == (data_dir / "raw").resolve()
    assert cfg.paths.manifests_dir == manifests_dir.resolve()

    injected = _write_synthetic_superviz_csvs(cfg.paths.raw_data_dir, cfg)

    # Zero network access: mock external version pinning
    def _fake_pin(manifests_dir: Path, cfg: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "external_baseline": {
                "repo_url": "https://github.com/nitvob/sqli-detector",
                "commit_sha": "0" * 40,
                "source": "mocked_test",
                "pretrained_weights_hosted": False,
                "effective_baseline_label": "B0_Nitvob_Repro",
            },
            "zenodo": {"record_id": "19627322", "source": "mocked_test", "files": []},
        }

    monkeypatch.setattr(ing, "pin_external_versions", _fake_pin)

    # Work around splits._canonicalize_dataframe scalar/iterable mismatch only?
    # No — call real build_standard_and_lofo_splits directly to catch real integration bugs!
    result = sp.build_standard_and_lofo_splits(
        cfg,
        seed=42,
        download=False,
        skip_hard_negatives=True,
    )

    # 1. All 7 manifest files exist
    expected_manifests = (
        "versions.json",
        "data_audit.json",
        "tamper_audit.json",
        "tamper_manifest.json",
        "split_manifest.json",
        "lofo_manifest.json",
        "suspicious_attack_audit.csv",
    )
    for fname in expected_manifests:
        assert (manifests_dir / fname).is_file(), f"Missing manifest: {fname}"

    split_manifest = json.loads((manifests_dir / "split_manifest.json").read_text(encoding="utf-8"))
    lofo_manifest = json.loads((manifests_dir / "lofo_manifest.json").read_text(encoding="utf-8"))
    data_audit = json.loads((manifests_dir / "data_audit.json").read_text(encoding="utf-8"))
    tamper_manifest = json.loads(
        (manifests_dir / "tamper_manifest.json").read_text(encoding="utf-8")
    )

    # 2. Gate 1 passed (both top-level gate1_passed and nested gate1_verification)
    assert result["gate1_verification"]["passed"] is True
    assert split_manifest["gate1_passed"] is True
    assert split_manifest["gate1_verification"]["passed"] is True
    assert lofo_manifest["gate1_passed"] is True
    assert lofo_manifest["gate1_verification"]["passed"] is True

    # 3. Hygiene stats reflect dropped train, insider, collision, and 14 admin templates
    assert data_audit["insider_audit"]["total_train_rows_seen"] == injected["train_rows_injected"]
    assert data_audit["ingestion"]["insider_rows_excluded"] == injected["insider_rows_injected"]
    assert data_audit["cross_label_conflict_purge"]["conflicting_norm_hashes"] >= 1
    assert data_audit["admin_template_exclusion"]["removed_template_count"] == 14
    assert "chardoubleencode" in tamper_manifest["tamper_to_family"]
    assert tamper_manifest["tamper_to_family"]["chardoubleencode"] == "F3_encoding"

    # 4. Standard Parquet files exist, no full_query column, no leaked rows
    std_names = (
        "D_train",
        "D_val",
        "T_unseen_tamper",
        "T_unseen_domain",
        "T_double_ood",
    )
    std_frames: dict[str, pd.DataFrame] = {}
    for name in std_names:
        pq_path = data_dir / "processed" / "standard" / f"{name}.parquet"
        assert pq_path.is_file(), f"Missing parquet: {pq_path}"
        frame = pd.read_parquet(pq_path)
        assert "full_query" not in frame.columns
        assert not frame["x_raw"].astype(str).str.startswith("TRAIN_ONLY_").any()
        assert not frame["x_raw"].astype(str).str.startswith("INSIDER_").any()
        assert not frame["attack_technique"].astype(str).str.lower().eq("insider").any()
        assert not frame["statement_type"].astype(str).str.lower().eq("internal").any()
        assert (
            frame["x_norm"].astype(str).str.lower() != injected["collision_payload"].lower()
        ).all()
        assert set(frame["query_template_id"].astype(str)).isdisjoint(injected["admin_tids"])
        std_frames[name] = frame

    # Also verify canonicalization produced real SHA-256 hex digests (not char-list reprs)
    d_train = std_frames["D_train"]
    assert d_train["norm_hash"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all(), (
        "norm_hash must be 64-char SHA-256 hex digests; got "
        f"{d_train['norm_hash'].iloc[0]!r}"
    )
    assert not d_train["x_norm"].astype(str).str.startswith("[").any()

    # 5. Exact 3-way attack_id & query_template_id disjointness (including Val-Test!)
    def _attack_ids(frame: pd.DataFrame) -> set[str]:
        atk = frame.loc[frame["label"] == 1]
        return set(atk["attack_id"].astype(str)) - {""}

    def _template_ids(frame: pd.DataFrame) -> set[str]:
        return set(frame["query_template_id"].astype(str)) - {""}

    tr_a, va_a, te_a = (
        _attack_ids(std_frames["D_train"]),
        _attack_ids(std_frames["D_val"]),
        _attack_ids(std_frames["T_unseen_tamper"]),
    )
    assert tr_a.isdisjoint(va_a)
    assert tr_a.isdisjoint(te_a)
    assert va_a.isdisjoint(te_a)

    tr_t, va_t, te_t = (
        _template_ids(std_frames["D_train"]),
        _template_ids(std_frames["D_val"]),
        _template_ids(std_frames["T_unseen_tamper"]),
    )
    assert tr_t.isdisjoint(va_t)
    assert tr_t.isdisjoint(te_t)
    assert va_t.isdisjoint(te_t)

    # 0% D_train ∩ D_val norm_hash overlap
    assert set(std_frames["D_train"]["norm_hash"]).isdisjoint(
        set(std_frames["D_val"]["norm_hash"])
    )

    # 0% A_ben_1 / A_ben_2 / A_ben_3 template & norm_hash overlap
    a_ben_3_df = pd.read_parquet(data_dir / "processed" / "standard" / "A_ben_3.parquet")
    assert "full_query" not in a_ben_3_df.columns
    pool_tids = {
        "A_ben_1": set(split_manifest["domain_a_benign_pools"]["A_ben_1"]["template_ids"]),
        "A_ben_2": set(split_manifest["domain_a_benign_pools"]["A_ben_2"]["template_ids"]),
        "A_ben_3": set(split_manifest["domain_a_benign_pools"]["A_ben_3"]["template_ids"]),
    }
    assert pool_tids["A_ben_1"].isdisjoint(pool_tids["A_ben_2"])
    assert pool_tids["A_ben_1"].isdisjoint(pool_tids["A_ben_3"])
    assert pool_tids["A_ben_2"].isdisjoint(pool_tids["A_ben_3"])

    t_ud = std_frames["T_unseen_domain"]
    t_do = std_frames["T_double_ood"]
    a1_h = set(t_ud.loc[t_ud["label"] == 0, "norm_hash"])
    a2_h = set(t_do.loc[t_do["label"] == 0, "norm_hash"])
    a3_h = set(a_ben_3_df["norm_hash"])
    assert a1_h.isdisjoint(a2_h)
    assert a1_h.isdisjoint(a3_h)
    assert a2_h.isdisjoint(a3_h)

    # 6. Active LOFO folds from configs/data.yaml (F1, F2, F4)
    for fold in cfg.data["lofo"]["fast_folds"]:
        fold_dir = data_dir / "processed" / "lofo" / fold
        held_family = lofo_manifest["folds"][fold]["held_out_family"]
        held_tampers = set(lofo_manifest["folds"][fold]["held_out_tampers"])
        f_tr = pd.read_parquet(fold_dir / "D_train.parquet")
        f_va = pd.read_parquet(fold_dir / "D_val.parquet")
        f_te = pd.read_parquet(fold_dir / "T_lofo.parquet")
        for fdf in (f_tr, f_va, f_te):
            assert "full_query" not in fdf.columns

        for fdf in (f_tr, f_va):
            atk = fdf.loc[fdf["label"] == 1]
            assert set(atk["tamper_method"].astype(str)).isdisjoint(held_tampers)
            assert held_family not in set(atk["tamper_family"].astype(str))

        n_ben = int((f_te["label"] == 0).sum())
        n_mal = int((f_te["label"] == 1).sum())
        assert n_mal > 0
        assert n_ben == 9 * n_mal


def test_cli_audit_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SQLI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SQLI_MANIFESTS_DIR", str(tmp_path / "manifests"))
    monkeypatch.setenv("SQLI_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("SQLI_RESULTS_DIR", str(tmp_path / "results"))

    rc = cli_main(["audit", "--seed", "42", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY RUN] Stage=audit seed=42" in out
    assert "Gate 1 zero-leakage verification" in out


def test_load_hard_negatives_never_fabricates(tmp_path: Path) -> None:
    # Case 1: All external hard-negative files missing
    empty_raw = tmp_path / "raw_empty"
    df_none, audit_none = ing.load_hard_negatives(
        empty_raw,
        domain_a_ben_3_df=None,
        seed=42,
        target_per_stratum=10,
    )
    assert df_none is None
    assert audit_none["status"] == "missing_all"
    assert audit_none["synthetic_rows_created"] == 0
    assert audit_none["total_rows"] == 0
    assert set(audit_none["expected_paths"].keys()) == {
        "H1_xss",
        "H2_http_csic2010",
        "H2_http_params2015",
        "H3_ag_news_test",
    }
    assert set(audit_none["missing_strata"]) == {"H1_xss", "H2_http", "H3_english"}

    # Case 2: Only partial H3 rows available from A_ben_3 (H1/H2 still missing)
    partial_a3 = pd.DataFrame(
        [
            {"label": 0, "user_inputs": "select from table order", "query_template_id": "A_T1"},
            {"label": 0, "user_inputs": "update group where drop", "query_template_id": "A_T2"},
        ]
    )
    df_part, audit_part = ing.load_hard_negatives(
        empty_raw,
        domain_a_ben_3_df=partial_a3,
        seed=42,
        target_per_stratum=10,
    )
    assert df_part is not None
    assert len(df_part) == 2
    assert bool((df_part["label"] == 0).all())
    assert audit_part["status"] == "partial_missing_external"
    assert audit_part["synthetic_rows_created"] == 0
    assert "H1_xss" in audit_part["missing_strata"]
    assert "H2_http" in audit_part["missing_strata"]
    assert set(audit_part["expected_paths"].keys()) == {
        "H1_xss",
        "H2_http_csic2010",
        "H2_http_params2015",
        "H3_ag_news_test",
    }


def test_real_superviz26_tamper_allocation(project_config: ProjectConfig) -> None:
    observed_8 = {
        "randomcase",
        "lowercase",
        "equaltolike",
        "sleep2getlock",
        "multiplespaces",
        "space2comment",
        "space2mysqlblank",
        "commentbeforeparentheses",
    }
    split = sp._split_tampers_by_family(
        observed_8,
        project_config.data["tamper_families"],
        seed=42,
    )
    assert split["unmapped_tampers"] == []
    assert "F_unmapped" not in split["per_family"]
    assert set(split["T_train"]).isdisjoint(split["T_val"])
    assert set(split["T_train"]).isdisjoint(split["T_test_unseen"])
    assert set(split["T_val"]).isdisjoint(split["T_test_unseen"])
    assert len(split["T_val"]) >= 2
    assert "space2mysqlblank" in split["T_val"]
    assert "space2comment" in split["T_test_unseen"]
    assert "commentbeforeparentheses" in split["T_test_unseen"]
    assert "sleep2getlock" in split["T_test_unseen"]
    assert len(set(split["T_test_unseen"]) & {"lowercase", "randomcase"}) == 0


def test_headerless_ag_news_csv_loading(tmp_path: Path) -> None:
    hn_dir = tmp_path / "hard_negatives"
    hn_dir.mkdir(parents=True)
    ag_csv = hn_dir / "ag_news_test.csv"
    ag_csv.write_text(
        '"3","Fears for pension after talks","Unions say select workers from group order"\n'
        '"4","Spacecraft launches","Clean sentence without any special homonym"\n'
        '"1","Market update today","Analysts drop forecast and update target table"\n',
        encoding="utf-8",
    )
    df, audit = ing.load_hard_negatives(
        tmp_path,
        domain_a_ben_3_df=None,
        seed=42,
        target_per_stratum=10,
    )
    assert df is not None
    assert len(df) == 2
    assert bool((df["label"] == 0).all())
    assert audit["strata"]["H3_english"]["ag_news_test"]["sampled"] == 2
