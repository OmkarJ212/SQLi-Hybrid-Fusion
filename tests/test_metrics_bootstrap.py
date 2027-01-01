"""Placeholder statistical evaluation tests for Step 5."""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="Pending Step 5 implementation (src/sqli_fusion/evaluation/bootstrap.py)")
def test_seed_averaged_delta_bootstrap_averages_diffs_not_logits() -> None:
    """Verify bootstrap averages per-seed metric deltas and emits 1 p-value per endpoint."""


@pytest.mark.skip(reason="Pending Step 5 implementation (src/sqli_fusion/evaluation/bootstrap.py)")
def test_holm_bonferroni_and_non_inferiority_gate() -> None:
    """Verify Holm adjustment and delta_TPR(tau*) >= -0.01 non-inferiority rule."""


@pytest.mark.skip(reason="Pending Step 5 (src/sqli_fusion/evaluation/calibration.py)")
def test_platt_scaling_final_fit_uses_full_val() -> None:
    """Verify OOF diagnostic runs first and final (a, b) fits on 100% of D_val."""
