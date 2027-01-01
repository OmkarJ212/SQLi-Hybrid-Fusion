"""Active unit tests for v3.1 configs, feature schema, provenance, CLI, and Colab notebook."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sqli_fusion.cli import main as cli_main
from sqli_fusion.config import (
    ProjectConfig,
    compute_config_hash,
    load_config,
    validate_config,
)
from sqli_fusion.features.schema import (
    BLOCK_A_SLICE,
    BLOCK_B_SLICE,
    BLOCK_C_SLICE,
    EXPECTED_FEATURE_DIM,
    FEATURE_NAMES,
    feature_dict_to_vector,
)
from sqli_fusion.models.registry import EXPECTED_NEW_PARAMS, load_model_specs
from sqli_fusion.provenance import RunTracker, atomic_write_json, make_run_id, read_json


def test_config_validates_all_v31_invariants(project_config: ProjectConfig) -> None:
    summaries = validate_config(project_config)
    assert len(summaries) == 4
    assert project_config.data["spec_version"] == "3.1"
    assert project_config.data["domains"]["A_OurAirports"]["total"] == 51
    assert project_config.data["domains"]["B_Sakila"]["total"] == 43
    assert project_config.data["domains"]["C_AdventureWorks"]["total"] == 62
    assert project_config.data["domains"]["D_OracleHR"]["total"] == 32
    assert project_config.data["domains"]["D_OracleHR"]["test"] == 7
    assert project_config.data["domains"]["D_OracleHR"]["test"] * 400 >= 2700


def test_config_hash_is_invariant_to_path_env_overrides(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_cfg = load_config(repo_root / "configs")
    base_hash = compute_config_hash(base_cfg)

    monkeypatch.setenv("SQLI_DATA_DIR", "/content/drive/MyDrive/sqli/data")
    monkeypatch.setenv("SQLI_ARTIFACTS_DIR", "/content/drive/MyDrive/sqli/artifacts")
    monkeypatch.setenv("SQLI_MANIFESTS_DIR", "/tmp/sqli_manifests")
    monkeypatch.setenv("SQLI_RESULTS_DIR", "/tmp/sqli_results")

    colab_cfg = load_config(repo_root / "configs")
    assert compute_config_hash(colab_cfg) == base_hash
    assert colab_cfg.paths.data_dir != base_cfg.paths.data_dir
    assert colab_cfg.paths.artifacts_dir != base_cfg.paths.artifacts_dir


def test_feature_schema_exact_30_dims_and_blocks() -> None:
    assert len(FEATURE_NAMES) == EXPECTED_FEATURE_DIM == 30
    assert len(set(FEATURE_NAMES)) == 30
    assert len(FEATURE_NAMES[BLOCK_A_SLICE]) == 8
    assert len(FEATURE_NAMES[BLOCK_B_SLICE]) == 10
    assert len(FEATURE_NAMES[BLOCK_C_SLICE]) == 12
    assert FEATURE_NAMES[0] == "f00_log_s_sql"
    assert FEATURE_NAMES[-1] == "f29_short_alpha_ratio"


def test_feature_dict_to_vector_validation() -> None:
    valid = {name: float(idx) * 0.1 for idx, name in enumerate(FEATURE_NAMES)}
    vec = feature_dict_to_vector(valid)
    assert len(vec) == 30
    assert vec[0] == pytest.approx(0.0)
    assert vec[29] == pytest.approx(2.9)

    missing = dict(valid)
    missing.pop(FEATURE_NAMES[0])
    with pytest.raises(ValueError, match="missing"):
        feature_dict_to_vector(missing)

    extra = dict(valid)
    extra["unexpected"] = 1.0
    with pytest.raises(ValueError, match="extra"):
        feature_dict_to_vector(extra)

    nan_dict = dict(valid)
    nan_dict[FEATURE_NAMES[5]] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        feature_dict_to_vector(nan_dict)

    bool_dict = dict(valid)
    bool_dict[FEATURE_NAMES[1]] = True  # type: ignore[assignment]
    with pytest.raises(ValueError, match="bool"):
        feature_dict_to_vector(bool_dict)


def test_model_registry_contains_13_models_and_exact_params(
    project_config: ProjectConfig,
) -> None:
    specs = load_model_specs(project_config)
    assert len(specs) == 13
    for model_id, expected_params in EXPECTED_NEW_PARAMS.items():
        assert model_id in specs
        assert specs[model_id].expected_new_params == expected_params
    assert specs["A1_GateOnly"].expected_new_params == 426_429
    assert specs["A2_Gate_ModDrop"].expected_new_params == 426_429
    assert specs["A3_Gate_ModDrop_Aux"].expected_new_params == 426_687
    assert specs["A3_Gate_ModDrop_Aux"].lambda_gate == 0.0
    assert specs["H2_Gated_Hybrid"].lambda_gate == 0.05


def test_provenance_run_tracker_and_atomic_json(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "payload.json"
    atomic_write_json(target, {"b": 2, "a": 1})
    assert read_json(target) == {"a": 1, "b": 2}
    assert not target.with_name("payload.json.tmp").exists()

    run_id = make_run_id("std", "H2_Gated_Hybrid", 42)
    assert run_id == "std__H2_Gated_Hybrid__seed42"
    with pytest.raises(ValueError):
        make_run_id("bad__proto", "H2_Gated_Hybrid", 42)

    registry_path = tmp_path / "results" / "registry.jsonl"
    tracker = RunTracker(
        tmp_path / "artifacts" / "runs",
        run_id,
        registry_path=registry_path,
        config_hash="abc123",
        data_manifest_hash="def456",
        lexical_manifest_hash="ghi789",
    )
    assert not tracker.is_completed()
    tracker.mark_running()
    assert not tracker.is_completed()
    tracker.mark_completed(metrics={"pr_auc": 0.9123})
    assert tracker.is_completed()

    status = tracker.read_status()
    assert status is not None
    assert status["state"] == "COMPLETED"
    assert status["config_hash"] == "abc123"
    assert status["metrics"]["pr_auc"] == pytest.approx(0.9123)

    lines = registry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["run_id"] == run_id


def test_cli_check_config_status_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["check-config"]) == 0
    out = capsys.readouterr().out
    assert "Spec v3.1" in out
    assert "config_hash:" in out
    assert "Registered models (13):" in out

    assert cli_main(["status"]) == 0
    status_out = capsys.readouterr().out
    assert "Manifests" in status_out

    assert cli_main(["train", "--suite", "primary", "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert "Planned runs (9):" in dry_out
    assert "std__B2_BERT_Retrained__seed42" in dry_out
    assert "std__H2_Gated_Hybrid__seed2026" in dry_out


def test_colab_notebook_valid_and_portable(repo_root: Path) -> None:
    nb_path = repo_root / "notebooks" / "colab_gpu_runner.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert "C:\\Users\\" not in raw
    assert "/Users/" not in raw
    assert "https://github.com/OmkarJ212/SQLi-Hybrid-Fusion.git" in raw

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 12
    assert any("pip install -q -e '.[colab,dev]'" in "".join(c["source"]) for c in nb["cells"])
