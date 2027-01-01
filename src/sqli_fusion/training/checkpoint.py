"""Atomic best/last checkpointing for crash-resumable Colab runs (Step 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_checkpoint_atomic(path: Path, state: dict[str, Any]) -> None:
    """Save PyTorch state dict via sibling .tmp file and os.replace."""
    raise NotImplementedError("Implement in Step 3 — see ARCHITECTURE.md §5.")


def load_checkpoint(path: Path, *, map_location: str = "cpu") -> dict[str, Any]:
    """Load checkpoint dictionary for exact mid-run resume or evaluation."""
    raise NotImplementedError("Implement in Step 3 — see ARCHITECTURE.md §5.")


__all__ = ["load_checkpoint", "save_checkpoint_atomic"]
