"""PyTorch Dataset and dynamic batch-padding collator (Step 3).

Implements ``SQLi_Hybrid_Spec.md`` §2.1 Stage 4 (budgeted WordPiece tokenization +
dynamic batch padding to ``min(max_tokens, batch_max_len)``) and §3.1 model inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from sqli_fusion.data.preprocess import extract_user_inputs, tokenize_budgeted


class SQLiFusionDataset(Dataset[dict[str, Any]]):
    """Dataset yielding budgeted token IDs, masks, optional ``[30]`` lexical feats, and labels."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: Any,
        lex_feats: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        *,
        max_tokens: int = 192,
        extract_json_params: bool = False,
    ) -> None:
        if int(max_tokens) <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")

        self.texts: list[Any] = list(texts)
        self.tokenizer = tokenizer
        self.max_tokens = int(max_tokens)
        self.extract_json_params = bool(extract_json_params)

        n_samples = len(self.texts)

        if lex_feats is not None:
            lex_arr = np.asarray(lex_feats, dtype=np.float32)
            if lex_arr.ndim != 2:
                raise ValueError(
                    f"lex_feats must be 2D [N, D], got shape {lex_arr.shape}"
                )
            if lex_arr.shape[0] != n_samples:
                raise ValueError(
                    f"Length mismatch: len(texts)={n_samples} vs "
                    f"lex_feats.shape[0]={lex_arr.shape[0]}"
                )
            self.lex_feats: np.ndarray | None = np.ascontiguousarray(lex_arr, dtype=np.float32)
        else:
            self.lex_feats = None

        if labels is not None:
            labels_arr = np.asarray(labels, dtype=np.float32)
            if labels_arr.ndim != 1:
                raise ValueError(
                    f"labels must be 1D [N], got shape {labels_arr.shape}"
                )
            if labels_arr.shape[0] != n_samples:
                raise ValueError(
                    f"Length mismatch: len(texts)={n_samples} vs "
                    f"labels.shape[0]={labels_arr.shape[0]}"
                )
            self.labels: np.ndarray | None = np.ascontiguousarray(labels_arr, dtype=np.float32)
        else:
            self.labels = None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n_samples = len(self.texts)
        if idx < 0:
            idx += n_samples
        if idx < 0 or idx >= n_samples:
            raise IndexError(f"Index {idx} out of range for dataset of size {n_samples}")

        raw_text = self.texts[idx]
        if self.extract_json_params:
            _, params = extract_user_inputs(raw_text)
        else:
            params = ("" if raw_text is None else str(raw_text),)

        encoded = tokenize_budgeted(
            params,
            self.tokenizer,
            max_tokens=self.max_tokens,
        )

        item: dict[str, Any] = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "row_idx": int(idx),
        }
        if self.lex_feats is not None:
            item["lex_feats"] = self.lex_feats[idx]
        if self.labels is not None:
            item["label"] = float(self.labels[idx])
        return item


def dynamic_collate_fn(
    batch: list[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    max_tokens: int = 192,
) -> dict[str, Any]:
    """Dynamically pad ``input_ids`` and ``attention_mask`` to ``min(max_tokens, batch_max)``."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    if int(max_tokens) <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")

    batch_size = len(batch)
    batch_max_len = max(len(item["input_ids"]) for item in batch)
    seq_len = min(int(max_tokens), int(batch_max_len))

    input_ids = torch.full((batch_size, seq_len), int(pad_token_id), dtype=torch.int64)
    attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.int64)

    for i, item in enumerate(batch):
        ids = item["input_ids"][:seq_len]
        mask = item["attention_mask"][:seq_len]
        if len(ids) != len(mask):
            raise ValueError(
                f"Batch item {i} has mismatched input_ids ({len(ids)}) "
                f"and attention_mask ({len(mask)}) lengths."
            )
        cur_len = len(ids)
        if cur_len > 0:
            input_ids[i, :cur_len] = torch.as_tensor(ids, dtype=torch.int64)
            attention_mask[i, :cur_len] = torch.as_tensor(mask, dtype=torch.int64)

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "row_idx": torch.tensor(
            [int(item.get("row_idx", i)) for i, item in enumerate(batch)],
            dtype=torch.int64,
        ),
    }

    if "lex_feats" in batch[0] and batch[0]["lex_feats"] is not None:
        lex_stacked = np.stack(
            [np.asarray(item["lex_feats"], dtype=np.float32) for item in batch],
            axis=0,
        )
        out["lex_feats"] = torch.from_numpy(lex_stacked).to(dtype=torch.float32)

    if "label" in batch[0] and batch[0]["label"] is not None:
        out["labels"] = torch.tensor(
            [float(item["label"]) for item in batch],
            dtype=torch.float32,
        )

    return out


__all__ = ["SQLiFusionDataset", "dynamic_collate_fn"]
