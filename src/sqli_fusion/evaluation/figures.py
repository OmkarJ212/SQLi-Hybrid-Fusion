"""Exploratory diagnostic figure rendering: Fig. 1 and Fig. 2 (Step 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_fig1_per_family_lofo(results_dir: Path, out_path: Path) -> Path:
    """Render grouped per-tamper-family & LOFO bar chart (B0b, B2, H1, H2)."""
    raise NotImplementedError("Implement in Step 6 — see SQLi_Hybrid_Spec.md §4.4.")


def render_fig2_gate_activations(
    h2_gates: Any,
    a3_unreg_gates: Any,
    out_path: Path,
) -> Path:
    """Render side-by-side regularized H2 vs. unregularized A3 gate distributions."""
    raise NotImplementedError("Implement in Step 6 — see SQLi_Hybrid_Spec.md §4.4.")


__all__ = ["render_fig1_per_family_lofo", "render_fig2_gate_activations"]
