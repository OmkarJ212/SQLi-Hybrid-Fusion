"""Stage-0 char (3,5)-gram TF-IDF + L2 Logistic Regression difficulty gate (Step 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_DEFAULT_TFIDF_PARAMS: dict[str, Any] = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "max_features": 50000,
    "sublinear_tf": True,
    "C": 1.0,
    "class_weight": {0: 1, 1: 2},
    "max_iter": 1000,
}


def _resolve_tfidf_params(cfg: Any | None, seed: int) -> dict[str, Any]:
    """Extract TF-IDF and LogisticRegression parameters from ProjectConfig or mapping."""
    overrides: Mapping[str, Any] = {}
    if cfg is not None:
        features = getattr(cfg, "features", None)
        if isinstance(features, Mapping):
            tfidf_section = features.get("tfidf")
            if isinstance(tfidf_section, Mapping):
                overrides = tfidf_section
        elif isinstance(cfg, Mapping):
            if isinstance(cfg.get("features"), Mapping) and isinstance(
                cfg["features"].get("tfidf"), Mapping
            ):
                overrides = cfg["features"]["tfidf"]
            elif isinstance(cfg.get("tfidf"), Mapping):
                overrides = cfg["tfidf"]
            else:
                overrides = cfg

    params = dict(_DEFAULT_TFIDF_PARAMS)
    if "analyzer" in overrides:
        params["analyzer"] = str(overrides["analyzer"])
    if "ngram_range" in overrides:
        raw_ngrams = overrides["ngram_range"]
        if len(raw_ngrams) != 2:
            raise ValueError(f"ngram_range must have length 2, got {raw_ngrams!r}")
        params["ngram_range"] = (int(raw_ngrams[0]), int(raw_ngrams[1]))
    if "max_features" in overrides:
        max_feat = overrides["max_features"]
        params["max_features"] = None if max_feat is None else int(max_feat)
    if "sublinear_tf" in overrides:
        params["sublinear_tf"] = bool(overrides["sublinear_tf"])
    if "logreg_c" in overrides:
        params["C"] = float(overrides["logreg_c"])
    elif "C" in overrides:
        params["C"] = float(overrides["C"])
    if "class_weight" in overrides:
        raw_cw = overrides["class_weight"]
        if isinstance(raw_cw, Mapping):
            params["class_weight"] = {int(k): float(v) for k, v in raw_cw.items()}
        else:
            params["class_weight"] = raw_cw
    if "max_iter" in overrides:
        params["max_iter"] = int(overrides["max_iter"])
    params["random_state"] = int(overrides.get("random_state", seed))
    return params


def _extract_texts(eval_value: Any) -> list[str]:
    """Accept either (texts, labels) tuple or texts sequence for an evaluation split."""
    if isinstance(eval_value, tuple) and len(eval_value) == 2:
        raw_texts = eval_value[0]
    else:
        raw_texts = eval_value
    return [str(t) for t in raw_texts]


def run_char_tfidf_logreg(
    train_texts: Sequence[str],
    train_labels: Any,
    eval_sets: Mapping[str, Any],
    *,
    cfg: Any | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit char (3,5)-gram TF-IDF + LogisticRegression strictly on D_train x_norm.

    Parameters
    ----------
    train_texts:
        Training payloads (canonicalized ``x_norm`` strings).
    train_labels:
        Binary integer labels aligned with ``train_texts``.
    eval_sets:
        Mapping of split name to either ``(texts, labels)`` or ``texts``.
    cfg:
        Optional ``ProjectConfig`` or mapping containing ``tfidf`` overrides.
    seed:
        Random seed for ``LogisticRegression``.

    Returns
    -------
    dict[str, Any]
        ``{"logits": {name: float32 array}, "vocab_size": int, "n_train": int, "params": dict}``.
    """
    texts_list = [str(t) for t in train_texts]
    y_train = np.asarray(train_labels, dtype=np.int64).reshape(-1)
    if len(texts_list) == 0:
        raise ValueError("train_texts must be non-empty.")
    if len(texts_list) != y_train.size:
        raise ValueError(
            f"train_texts length ({len(texts_list)}) != train_labels length ({y_train.size})."
        )

    params = _resolve_tfidf_params(cfg, seed)
    vectorizer = TfidfVectorizer(
        analyzer=params["analyzer"],
        ngram_range=params["ngram_range"],
        max_features=params["max_features"],
        sublinear_tf=params["sublinear_tf"],
    )
    X_train = vectorizer.fit_transform(texts_list)

    clf = LogisticRegression(
        C=params["C"],
        class_weight=params["class_weight"],
        max_iter=params["max_iter"],
        random_state=params["random_state"],
    )
    clf.fit(X_train, y_train)

    logits: dict[str, np.ndarray] = {}
    for split_name, eval_value in eval_sets.items():
        eval_texts = _extract_texts(eval_value)
        X_eval = vectorizer.transform(eval_texts)
        raw_logits = np.asarray(clf.decision_function(X_eval), dtype=np.float32)
        logits[str(split_name)] = raw_logits

    return {
        "logits": logits,
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "n_train": int(len(texts_list)),
        "params": params,
    }


__all__ = ["run_char_tfidf_logreg"]
