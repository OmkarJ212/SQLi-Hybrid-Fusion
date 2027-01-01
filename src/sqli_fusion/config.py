"""Configuration loading, env-var path resolution, hashing, and v3.1 invariant validation."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sqli_fusion.features.schema import (
    BLOCK_A_SLICE,
    BLOCK_B_SLICE,
    BLOCK_C_SLICE,
    EXPECTED_FEATURE_DIM,
    FEATURE_NAMES,
)

CONFIG_FILENAMES = ("paths", "data", "features", "training", "models", "evaluation")


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upward for pyproject.toml."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class PathsConfig:
    """Resolved filesystem paths with environment variable overrides."""

    repo_root: Path
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    artifacts_dir: Path
    manifests_dir: Path
    results_dir: Path

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    @property
    def runs_dir(self) -> Path:
        return self.artifacts_dir / "runs"

    @property
    def registry_path(self) -> Path:
        return self.results_dir / "registry.jsonl"


@dataclass(frozen=True)
class ProjectConfig:
    """Full typed container for all 6 YAML configuration files."""

    config_dir: Path
    paths: PathsConfig
    data: dict[str, Any]
    features: dict[str, Any]
    training: dict[str, Any]
    models: dict[str, Any]
    evaluation: dict[str, Any]

    def experiment_dict(self) -> dict[str, Any]:
        """Return experiment config excluding machine-local filesystem paths."""
        return {
            "data": self.data,
            "features": self.features,
            "training": self.training,
            "models": self.models,
            "evaluation": self.evaluation,
        }


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return loaded


def _resolve_path(raw: str | Path, repo_root: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (repo_root / path).resolve()


def _resolve_paths(raw_paths: dict[str, Any], repo_root: Path) -> PathsConfig:
    data_env = os.environ.get("SQLI_DATA_DIR")
    if data_env:
        data_dir = _resolve_path(data_env, repo_root)
        raw_data_dir = data_dir / "raw"
        processed_data_dir = data_dir / "processed"
    else:
        data_dir = _resolve_path(raw_paths["data_dir"], repo_root)
        raw_data_dir = _resolve_path(raw_paths["raw_data_dir"], repo_root)
        processed_data_dir = _resolve_path(raw_paths["processed_data_dir"], repo_root)

    artifacts_raw = os.environ.get("SQLI_ARTIFACTS_DIR") or raw_paths["artifacts_dir"]
    manifests_raw = os.environ.get("SQLI_MANIFESTS_DIR") or raw_paths["manifests_dir"]
    results_raw = os.environ.get("SQLI_RESULTS_DIR") or raw_paths["results_dir"]

    return PathsConfig(
        repo_root=repo_root,
        data_dir=data_dir,
        raw_data_dir=raw_data_dir,
        processed_data_dir=processed_data_dir,
        artifacts_dir=_resolve_path(artifacts_raw, repo_root),
        manifests_dir=_resolve_path(manifests_raw, repo_root),
        results_dir=_resolve_path(results_raw, repo_root),
    )


def load_config(config_dir: Path | None = None) -> ProjectConfig:
    """Load all 6 YAML configuration files and resolve portable paths."""
    if config_dir is None:
        repo_root = find_repo_root()
        resolved_dir = repo_root / "configs"
    else:
        resolved_dir = Path(config_dir).resolve()
        repo_root = resolved_dir.parent

    raw_sections = {name: _load_yaml(resolved_dir / f"{name}.yaml") for name in CONFIG_FILENAMES}
    paths = _resolve_paths(raw_sections["paths"], repo_root)

    return ProjectConfig(
        config_dir=resolved_dir,
        paths=paths,
        data=raw_sections["data"],
        features=raw_sections["features"],
        training=raw_sections["training"],
        models=raw_sections["models"],
        evaluation=raw_sections["evaluation"],
    )


def compute_config_hash(cfg: ProjectConfig) -> str:
    """Compute a deterministic SHA-256 hash independent of machine-local paths."""
    canonical = json.dumps(
        cfg.experiment_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _check_template_feasibility(cfg: ProjectConfig, errors: list[str]) -> list[str]:
    """Validate exact v3.1 non-admin template counts and cap-400 benign quota clearance."""
    summaries: list[str] = []
    domains = cfg.data["domains"]
    splits = cfg.data["splits"]
    default_cap = cfg.data["caps"]["default_template_id_cap"]
    expected_totals = {
        "A_OurAirports": 51,
        "B_Sakila": 43,
        "C_AdventureWorks": 62,
        "D_OracleHR": 32,
    }
    expected_shared_admin = cfg.data["expected_shared_admin_templates"]

    for dom_name, exp_total in expected_totals.items():
        if dom_name not in domains:
            errors.append(f"Missing domain config: {dom_name}")
            continue
        dom = domains[dom_name]
        if dom["raw_total"] - expected_shared_admin != dom["total"]:
            errors.append(
                f"{dom_name}: raw_total({dom['raw_total']}) - {expected_shared_admin} != "
                f"total({dom['total']})"
            )
        if dom["total"] != exp_total:
            errors.append(f"{dom_name}: expected non-admin total {exp_total}, got {dom['total']}")

        if dom_name == "A_OurAirports":
            pools = dom["ben_pools"]
            pool_sum = sum(pools.values())
            if pool_sum != dom["total"]:
                errors.append(f"{dom_name}: ben_pools sum {pool_sum} != total {dom['total']}")
            for pool_key, need_key in (
                ("A_ben_1", "T_unseen_domain"),
                ("A_ben_2", "T_double_ood"),
                ("A_ben_2", "T_lofo"),
            ):
                cap_rows = pools[pool_key] * default_cap
                needed = splits[need_key]["benign"]
                if cap_rows < needed:
                    errors.append(
                        f"{dom_name}/{pool_key} for {need_key}: capacity {cap_rows} < {needed}"
                    )
            summaries.append(
                f"{dom_name}: total={dom['total']} pools={pools} (cap={default_cap} OK)"
            )
        else:
            alloc_sum = dom["train"] + dom["val"] + dom["test"]
            if alloc_sum != dom["total"]:
                errors.append(f"{dom_name}: train+val+test {alloc_sum} != total {dom['total']}")
            # Source splits are evenly divided across 3 domains (ceil for safe clearance)
            for split_key, alloc_key in (
                ("D_train", "train"),
                ("D_val", "val"),
                ("T_unseen_tamper", "test"),
            ):
                cap_rows = dom[alloc_key] * default_cap
                needed_per_domain = -(-splits[split_key]["benign"] // 3)
                if cap_rows < needed_per_domain:
                    errors.append(
                        f"{dom_name}/{alloc_key} for {split_key}: capacity {cap_rows} < "
                        f"{needed_per_domain}"
                    )
            summaries.append(
                f"{dom_name}: total={dom['total']} "
                f"train/val/test={dom['train']}/{dom['val']}/{dom['test']} (cap={default_cap} OK)"
            )
    return summaries


def validate_config(cfg: ProjectConfig) -> list[str]:
    """Validate all locked v3.1 invariants; raises ValueError on any violation."""
    errors: list[str] = []

    if cfg.data.get("spec_version") != "3.1":
        errors.append(f"Expected spec_version '3.1', got {cfg.data.get('spec_version')!r}")

    if cfg.data.get("input_column") != "user_inputs":
        errors.append("input_column must be 'user_inputs'")
    if not cfg.data.get("exclude_superviz25", False):
        errors.append("exclude_superviz25 must be True")
    if not cfg.data.get("use_only_test_split", False):
        errors.append("use_only_test_split must be True")
    if not cfg.data.get("exclude_insider_rows", False):
        errors.append("exclude_insider_rows must be True")
    if not cfg.data.get("purge_cross_label_norm_hash", False):
        errors.append("purge_cross_label_norm_hash must be True")
    if not cfg.data.get("exclude_shared_admin_templates", False):
        errors.append("exclude_shared_admin_templates must be True")

    all_tampers = {
        t for members in cfg.data.get("tamper_families", {}).values() for t in members
    }
    if "chardoubleencode" not in all_tampers:
        errors.append("tamper_families must contain 'chardoubleencode'")
    if "doubleencode" in all_tampers:
        errors.append("tamper_families must not contain typo 'doubleencode'")

    summaries = _check_template_feasibility(cfg, errors)

    # Feature invariants
    feat_dim = cfg.features.get("feature_dim")
    if feat_dim != EXPECTED_FEATURE_DIM or len(FEATURE_NAMES) != EXPECTED_FEATURE_DIM:
        errors.append(
            f"Feature dimension mismatch: config={feat_dim}, schema={len(FEATURE_NAMES)}, "
            f"expected={EXPECTED_FEATURE_DIM}"
        )
    if (
        len(FEATURE_NAMES[BLOCK_A_SLICE]) != 8
        or len(FEATURE_NAMES[BLOCK_B_SLICE]) != 10
        or len(FEATURE_NAMES[BLOCK_C_SLICE]) != 12
    ):
        errors.append("Feature block slices must be 8 + 10 + 12 = 30")

    ac_sum = sum(cfg.features.get("ac_categories", {}).values())
    if ac_sum != 175 or cfg.features.get("ac_total_patterns") != 175:
        errors.append(f"Aho-Corasick category sum must equal 175, got {ac_sum}")

    if cfg.features.get("allow_oracle_decoders", True):
        errors.append("allow_oracle_decoders must be False")
    if cfg.features.get("allow_xss_signatures", True):
        errors.append("allow_xss_signatures must be False")

    # Training invariants
    loss_cfg = cfg.training.get("loss", {})
    if loss_cfg.get("type") != "bce_with_logits" or loss_cfg.get("pos_weight") != 2.0:
        errors.append("Unified loss must be bce_with_logits with pos_weight=2.0")

    # Evaluation invariants
    conf = cfg.evaluation.get("confirmatory", {})
    if conf.get("bootstrap_mode") != "seed_averaged_delta":
        errors.append("confirmatory.bootstrap_mode must be 'seed_averaged_delta'")
    if conf.get("non_inferiority_margin_tpr") != -0.01:
        errors.append("confirmatory.non_inferiority_margin_tpr must be -0.01")
    if conf.get("correction") != "holm_bonferroni":
        errors.append("confirmatory.correction must be 'holm_bonferroni'")

    # Model registry sanity
    models_map = cfg.models.get("models", {})
    required_models = {
        "B0_Nitvob_OffShelf",
        "B0b_CharTFIDF_LR",
        "B1_Lexical_Only",
        "B2_BERT_Retrained",
        "H1_Symmetric_Concat",
        "A1_GateOnly",
        "A2_Gate_ModDrop",
        "A3_Gate_ModDrop_Aux",
        "H2_Gated_Hybrid",
        "C1_B0_on_x_norm",
        "C2_B1_LightGBM",
        "C3_LateFusion_Stack",
        "C4_BERT_Raw",
    }
    missing = sorted(required_models - set(models_map.keys()))
    if missing:
        errors.append(f"Missing required models in configs/models.yaml: {missing}")

    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Configuration validation failed:\n  - {joined}")

    return summaries


__all__ = [
    "PathsConfig",
    "ProjectConfig",
    "compute_config_hash",
    "find_repo_root",
    "load_config",
    "validate_config",
]
