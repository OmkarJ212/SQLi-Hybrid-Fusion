"""Atomic best/last checkpointing and RNG state capture for resumable runs (Step 3)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and (when available) CUDA RNG states."""
    cuda_state: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_state = [t.cpu() for t in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_state,
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states captured earlier."""
    if not rng_state:
        return

    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])

    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])

    torch_cpu = rng_state.get("torch_cpu")
    if torch_cpu is not None:
        if not isinstance(torch_cpu, torch.Tensor):
            torch_cpu = torch.as_tensor(torch_cpu, dtype=torch.uint8)
        torch.set_rng_state(torch_cpu.to(device="cpu", dtype=torch.uint8))

    torch_cuda = rng_state.get("torch_cuda")
    if torch_cuda is not None and torch.cuda.is_available():
        if len(torch_cuda) == torch.cuda.device_count():
            states = [
                (
                    s
                    if isinstance(s, torch.Tensor)
                    else torch.as_tensor(s, dtype=torch.uint8)
                ).to(device="cpu", dtype=torch.uint8)
                for s in torch_cuda
            ]
            torch.cuda.set_rng_state_all(states)


def save_checkpoint_atomic(path: Path, state: dict[str, Any]) -> None:
    """Save PyTorch checkpoint dictionary via sibling ``.tmp`` file, fsync, and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def load_checkpoint(path: Path, *, map_location: str = "cpu") -> dict[str, Any]:
    """Load checkpoint dictionary for exact mid-run resume or evaluation."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {target}")
    loaded = torch.load(target, map_location=map_location, weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Expected dict checkpoint in {target}, got {type(loaded).__name__}"
        )
    return loaded


__all__ = [
    "capture_rng_state",
    "load_checkpoint",
    "restore_rng_state",
    "save_checkpoint_atomic",
]
