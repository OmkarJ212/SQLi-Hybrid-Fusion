"""Model architectures parameterized from shared components to prevent drift (Step 3)."""

from __future__ import annotations

from typing import Any


class LexicalOnlyNet:
    """B1_Lexical_Only: [30 -> 128 -> 128 -> 64 -> 1] (45,885 params)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1 & §4.2.")


class BertClassifierNet:
    """B2_BERT_Retrained / C4_BERT_Raw: 12-layer BERT + Pool + Linear(768, 1) (99,329 new)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1 & §4.2.")


class HybridSQLiNet:
    """Unified parameterized architecture for H1, A1, A2, A3, and H2 (401,213 / 426,687 new)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Implement in Step 3 — see SQLi_Hybrid_Spec.md §3.1 & §4.2–4.3.")


__all__ = ["BertClassifierNet", "HybridSQLiNet", "LexicalOnlyNet"]
