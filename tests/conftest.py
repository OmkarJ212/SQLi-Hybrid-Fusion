"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from sqli_fusion.config import ProjectConfig, find_repo_root, load_config


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return find_repo_root()


@pytest.fixture(scope="session")
def project_config(repo_root: Path) -> ProjectConfig:
    return load_config(repo_root / "configs")
