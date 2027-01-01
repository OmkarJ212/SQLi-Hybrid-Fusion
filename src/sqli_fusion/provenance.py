"""Content-addressed provenance, atomic JSON writes, and resumable run tracking."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqli_fusion import SPEC_VERSION


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 digest for a file streamed in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def make_run_id(protocol: str, model_id: str, seed: int) -> str:
    """Build deterministic run identifier: {protocol}__{model_id}__seed{seed}."""
    for label, value in (("protocol", protocol), ("model_id", model_id)):
        if not value or "__" in value or " " in value or "/" in value or "\\" in value:
            raise ValueError(f"Invalid {label} for run_id: {value!r}")
    return f"{protocol}__{model_id}__seed{int(seed)}"


def get_git_info(repo_root: Path) -> dict[str, Any]:
    """Read git SHA, branch, and dirty state with safe fallback if git is unavailable."""
    info: dict[str, Any] = {"git_sha": "unknown", "git_branch": "unknown", "git_dirty": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if sha.returncode == 0 and sha.stdout.strip():
            info["git_sha"] = sha.stdout.strip()

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if branch.returncode == 0 and branch.stdout.strip():
            info["git_branch"] = branch.stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if status.returncode == 0:
            info["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via sibling .tmp file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


class RunTracker:
    """Manage atomic per-run status files and append-only results registry."""

    def __init__(
        self,
        runs_dir: Path,
        run_id: str,
        *,
        registry_path: Path | None = None,
        config_hash: str = "",
        data_manifest_hash: str = "",
        lexical_manifest_hash: str = "",
        repo_root: Path | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.status_path = self.run_dir / "status.json"
        self.registry_path = Path(registry_path) if registry_path is not None else None
        self.config_hash = config_hash
        self.data_manifest_hash = data_manifest_hash
        self.lexical_manifest_hash = lexical_manifest_hash
        self.repo_root = repo_root

    def _base_record(self, state: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        record: dict[str, Any] = {
            "run_id": self.run_id,
            "state": state,
            "updated_at": utc_now_iso(),
            "spec_version": SPEC_VERSION,
            "config_hash": self.config_hash,
            "data_manifest_hash": self.data_manifest_hash,
            "lexical_manifest_hash": self.lexical_manifest_hash,
        }
        if self.repo_root is not None:
            record.update(get_git_info(self.repo_root))
        if extra:
            record.update(extra)
        return record

    def read_status(self) -> dict[str, Any] | None:
        if not self.status_path.is_file():
            return None
        return read_json(self.status_path)

    def is_completed(self) -> bool:
        status = self.read_status()
        return status is not None and status.get("state") == "COMPLETED"

    def mark_pending(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        record = self._base_record("PENDING", extra)
        atomic_write_json(self.status_path, record)
        return record

    def mark_running(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        record = self._base_record("RUNNING", extra)
        atomic_write_json(self.status_path, record)
        return record

    def mark_failed(self, error: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"error": error}
        if extra:
            payload.update(extra)
        record = self._base_record("FAILED", payload)
        atomic_write_json(self.status_path, record)
        return record

    def mark_completed(
        self,
        metrics: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if metrics is not None:
            payload["metrics"] = metrics
        if extra:
            payload.update(extra)
        record = self._base_record("COMPLETED", payload)
        atomic_write_json(self.status_path, record)
        if self.registry_path is not None:
            append_registry(self.registry_path, record)
        return record


def append_registry(registry_path: Path, record: dict[str, Any]) -> None:
    """Append a single JSONL record to results/registry.jsonl."""
    target = Path(registry_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n"
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


__all__ = [
    "RunTracker",
    "append_registry",
    "atomic_write_json",
    "get_git_info",
    "make_run_id",
    "read_json",
    "sha256_bytes",
    "sha256_file",
    "utc_now_iso",
]
