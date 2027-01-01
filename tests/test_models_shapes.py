"""Placeholder shape, parameter-count, and loss tests for Step 3."""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="Pending Step 3 implementation (src/sqli_fusion/models/architectures.py)")
def test_exact_trainable_parameter_counts() -> None:
    """Verify B1=45,885, B2=99,329, H1=401,213, A1/A2=426,429, A3/H2=426,687."""


@pytest.mark.skip(reason="Pending Step 3 implementation (src/sqli_fusion/models/architectures.py)")
def test_aux_heads_tapped_before_modality_dropout() -> None:
    """Verify z_bert and z_lex are invariant to modality dropout override on g."""


@pytest.mark.skip(reason="Pending Step 3 implementation (src/sqli_fusion/training/losses.py)")
def test_per_channel_gate_regularizer_catches_64_64_collapse() -> None:
    """Verify half-0/half-1 collapsed gate channels yield R_gate == 0.25."""
