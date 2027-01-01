"""Stage-0 char (3,5)-gram TF-IDF + L2 Logistic Regression difficulty gate (Step 2)."""

from __future__ import annotations

from typing import Any


def run_char_tfidf_logreg(
    train_texts: list[str],
    train_labels: Any,
    eval_sets: dict[str, tuple[list[str], Any]],
    *,
    cfg: Any | None = None,
) -> dict[str, Any]:
    """Fit char (3,5)-gram TF-IDF + LogisticRegression strictly on D_train x_norm."""
    raise NotImplementedError("Implement in Step 2 — see SQLi_Hybrid_Spec.md §4.1.")


__all__ = ["run_char_tfidf_logreg"]
