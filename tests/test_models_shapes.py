"""Active shape, parameter-count, pooling, optimizer, dataset, and loss tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

from sqli_fusion.config import ProjectConfig
from sqli_fusion.data.dataset import SQLiFusionDataset, dynamic_collate_fn
from sqli_fusion.models.architectures import HybridSQLiNet
from sqli_fusion.models.components import ElementwiseAffine, MaskedAttentionPool
from sqli_fusion.models.registry import EXPECTED_NEW_PARAMS, build_model, count_new_params
from sqli_fusion.training.losses import per_channel_gate_regularizer
from sqli_fusion.training.optim import build_optimizer_and_scheduler


def _make_tiny_bert() -> BertModel:
    cfg = BertConfig(
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        vocab_size=512,
    )
    return BertModel(cfg)


class _WhitespaceMockTokenizer:
    """Deterministic offline tokenizer requiring zero HuggingFace downloads."""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    unk_token_id = 3

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_attention_mask: bool = True,
        **kwargs: Any,
    ) -> dict[str, list[int]]:
        del kwargs
        tokens = str(text).split()
        # Deterministic byte-sum mapping avoids PYTHONHASHSEED variation.
        ids = [(sum(tok.encode("utf-8")) % 490) + 10 for tok in tokens]
        if add_special_tokens:
            ids = [self.cls_token_id, *ids, self.sep_token_id]
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        out: dict[str, list[int]] = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        return out

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> list[int]:
        return self(
            text,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
            **kwargs,
        )["input_ids"]


def test_exact_trainable_parameter_counts(project_config: ProjectConfig) -> None:
    """Verify exact new trainable params across all 8 PyTorch models."""
    expected = {
        "B1_Lexical_Only": 45_885,
        "B2_BERT_Retrained": 99_329,
        "C4_BERT_Raw": 99_329,
        "H1_Symmetric_Concat": 401_213,
        "A1_GateOnly": 426_429,
        "A2_Gate_ModDrop": 426_429,
        "A3_Gate_ModDrop_Aux": 426_687,
        "H2_Gated_Hybrid": 426_687,
    }
    assert set(expected.keys()) == set(EXPECTED_NEW_PARAMS.keys())

    for model_id, exp_count in expected.items():
        assert EXPECTED_NEW_PARAMS[model_id] == exp_count
        bert = None if model_id == "B1_Lexical_Only" else _make_tiny_bert()
        model = build_model(model_id, project_config, bert_model=bert)
        assert count_new_params(model) == exp_count, f"Mismatch for {model_id}"


def test_aux_heads_tapped_before_modality_dropout() -> None:
    """Verify z_bert and z_lex are bit-identical across drop_bert/drop_lex/both."""
    torch.manual_seed(7)
    model = HybridSQLiNet(
        fusion_mode="gate",
        use_mod_drop=True,
        use_aux_heads=True,
        p_drop_bert=0.20,
        p_drop_lex=0.10,
        bert_model=_make_tiny_bert(),
    )
    model.eval()

    batch_size, seq_len = 4, 12
    input_ids = torch.randint(10, 500, (batch_size, seq_len), dtype=torch.int64)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.int64)
    lex_feats = torch.randn(batch_size, 30, dtype=torch.float32)

    with torch.no_grad():
        out_drop_bert = model(
            input_ids,
            attention_mask,
            lex_feats,
            force_mod_draw=torch.full((batch_size,), 0.05, dtype=torch.float32),
        )
        out_drop_lex = model(
            input_ids,
            attention_mask,
            lex_feats,
            force_mod_draw=torch.full((batch_size,), 0.25, dtype=torch.float32),
        )
        out_both = model(
            input_ids,
            attention_mask,
            lex_feats,
            force_mod_draw=torch.full((batch_size,), 0.90, dtype=torch.float32),
        )

    assert out_drop_bert["z_bert"] is not None
    assert out_drop_bert["z_lex"] is not None
    assert torch.equal(out_drop_bert["z_bert"], out_both["z_bert"])
    assert torch.equal(out_drop_lex["z_bert"], out_both["z_bert"])
    assert torch.equal(out_drop_bert["z_lex"], out_both["z_lex"])
    assert torch.equal(out_drop_lex["z_lex"], out_both["z_lex"])

    assert torch.all(out_drop_bert["g_eff"] == 0.0)
    assert torch.all(out_drop_lex["g_eff"] == 1.0)
    assert torch.equal(out_both["g_eff"], out_both["g_raw"])
    assert not torch.any(out_drop_bert["active_mask"])
    assert not torch.any(out_drop_lex["active_mask"])
    assert torch.all(out_both["active_mask"])


def test_per_channel_gate_regularizer_catches_64_64_collapse() -> None:
    """Verify 64-zero/64-one collapse yields exact 0.25, all-0.5 yields 0.0, empty mask -> 0.0."""
    g_collapsed = torch.cat([torch.zeros(6, 64), torch.ones(6, 64)], dim=1)
    assert g_collapsed.shape == (6, 128)
    reg_collapsed = per_channel_gate_regularizer(g_collapsed)
    assert torch.isfinite(reg_collapsed)
    assert reg_collapsed.item() == pytest.approx(0.25, abs=1e-7)

    g_balanced = torch.full((6, 128), 0.5, dtype=torch.float32)
    reg_balanced = per_channel_gate_regularizer(g_balanced)
    assert torch.isfinite(reg_balanced)
    assert reg_balanced.item() == pytest.approx(0.0, abs=1e-7)

    g_req = torch.rand(4, 128, dtype=torch.float32, requires_grad=True)
    all_false = torch.zeros(4, dtype=torch.bool)
    reg_empty = per_channel_gate_regularizer(g_req, active_mask=all_false)
    assert torch.isfinite(reg_empty)
    assert reg_empty.item() == pytest.approx(0.0, abs=1e-7)
    reg_empty.backward()
    assert g_req.grad is not None and torch.isfinite(g_req.grad).all()


def test_masked_attention_pool_amp_and_zero_mask_safety() -> None:
    """Verify MaskedAttentionPool emits zero NaNs in float32 and float16 on edge masks."""
    torch.manual_seed(11)
    pool = MaskedAttentionPool(hidden_dim=768, attn_dim=128)
    pool.eval()

    single_mask = torch.zeros(2, 10, dtype=torch.int64)
    single_mask[:, 0] = 1
    all_zero_mask = torch.zeros(2, 10, dtype=torch.int64)

    for dtype in (torch.float32, torch.float16):
        pool_cast = pool.to(dtype=dtype)
        hidden = torch.randn(2, 10, 768, dtype=dtype)
        with torch.no_grad():
            out_single = pool_cast(hidden, single_mask)
            out_zero = pool_cast(hidden, all_zero_mask)

        assert out_single.shape == (2, 768)
        assert out_single.dtype == dtype
        assert torch.isfinite(out_single).all()
        assert torch.allclose(out_single, hidden[:, 0, :], atol=1e-3, rtol=1e-3)

        assert out_zero.shape == (2, 768)
        assert out_zero.dtype == dtype
        assert torch.isfinite(out_zero).all()
        assert torch.all(out_zero == 0.0)


def test_differential_lr_optimizer_and_wd_groups(project_config: ProjectConfig) -> None:
    """Verify layer LR decay, embedding/head LRs, wd=0/0.01 split, and warmup+cosine."""
    model = HybridSQLiNet(
        fusion_mode="gate",
        use_mod_drop=True,
        use_aux_heads=True,
        bert_model=_make_tiny_bert(),
    )
    total_steps = 20
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, project_config, total_steps=total_steps
    )

    group_by_name = {g["name"]: g for g in optimizer.param_groups}
    # LambdaLR initializes step=0 with warmup factor 1/warmup_steps (0.5 here),
    # so base LRs live in initial_lr while current lr equals initial_lr * 0.5.
    assert group_by_name["bert.embeddings.decay"]["initial_lr"] == pytest.approx(1e-5)
    assert group_by_name["bert.encoder.layer.01.decay"]["initial_lr"] == pytest.approx(2e-5)
    assert group_by_name["bert.encoder.layer.00.decay"]["initial_lr"] == pytest.approx(2e-5 * 0.95)
    assert group_by_name["head.decay"]["initial_lr"] == pytest.approx(3e-4)

    no_decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (torch.nn.LayerNorm, ElementwiseAffine)):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))

    for g in optimizer.param_groups:
        if g["name"].endswith(".no_decay"):
            assert g["weight_decay"] == pytest.approx(0.0)
        else:
            assert g["weight_decay"] == pytest.approx(0.01)
            for p in g["params"]:
                assert p.ndim >= 2
                assert id(p) not in no_decay_ids

    # Verify biases, LayerNorm, and ElementwiseAffine are strictly in no_decay groups.
    for name, p in model.named_parameters():
        if name.endswith(".bias") or id(p) in no_decay_ids:
            matching = [g for g in optimizer.param_groups if any(q is p for q in g["params"])]
            assert len(matching) == 1
            assert matching[0]["weight_decay"] == pytest.approx(0.0)

    # Check linear warmup (warmup_steps = round(0.10 * 20) = 2) + cosine decay.
    lr_hist: list[float] = []
    base_head_lr = group_by_name["head.decay"]["initial_lr"]
    head_idx = next(i for i, g in enumerate(optimizer.param_groups) if g["name"] == "head.decay")
    for _ in range(total_steps + 1):
        lr_hist.append(float(scheduler.get_last_lr()[head_idx]))
        optimizer.step()
        scheduler.step()

    assert lr_hist[0] == pytest.approx(base_head_lr * 0.5)
    assert lr_hist[1] == pytest.approx(base_head_lr * 1.0)
    assert lr_hist[2] == pytest.approx(base_head_lr * 1.0)
    assert lr_hist[10] < lr_hist[2]
    assert lr_hist[-1] == pytest.approx(1e-6, rel=1e-3, abs=1e-7)


def test_dataset_dynamic_padding_truncation() -> None:
    """Verify dynamic padding to batch max <= max_tokens and stacked lex_feats/labels."""
    tok = _WhitespaceMockTokenizer()
    texts = [
        "select id from users",
        "union all select password from accounts where 1=1 or 2=2 and 3=3",
        "hello world " * 40,
    ]
    lex = np.arange(3 * 30, dtype=np.float32).reshape(3, 30)
    labels = np.array([0, 1, 1], dtype=np.float32)

    ds = SQLiFusionDataset(texts, tok, lex_feats=lex, labels=labels, max_tokens=20)
    assert len(ds) == 3

    short_batch = dynamic_collate_fn([ds[0], ds[1]], pad_token_id=tok.pad_token_id, max_tokens=20)
    assert short_batch["input_ids"].shape[0] == 2
    assert short_batch["input_ids"].shape[1] < 20
    assert short_batch["attention_mask"].shape == short_batch["input_ids"].shape
    assert short_batch["lex_feats"].shape == (2, 30)
    assert short_batch["labels"].shape == (2,)
    assert torch.equal(short_batch["labels"], torch.tensor([0.0, 1.0], dtype=torch.float32))
    assert (short_batch["input_ids"][0, short_batch["attention_mask"][0] == 0] == 0).all()

    long_batch = dynamic_collate_fn(
        [ds[0], ds[1], ds[2]], pad_token_id=tok.pad_token_id, max_tokens=20
    )
    assert long_batch["input_ids"].shape == (3, 20)
    assert long_batch["attention_mask"].shape == (3, 20)
    assert long_batch["lex_feats"].shape == (3, 30)
    assert long_batch["labels"].shape == (3,)
