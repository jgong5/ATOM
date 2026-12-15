# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 sparse paged attention past one FlyDSL plan's sequences.

A sparse row plans one sequence a (token, local KV head), and aiter's planner
keeps one LDS int32 a sequence: 81792 on gfx1250. PP x TP1 keeps all 4 KV heads
a rank, so a 32768-token prefill (131072 sequences) needs two plans. The paged
decode is a stub that records what it was given, so the chunk slices, output
offsets and step plans are checked without a GPU.

Ported with the change from ROCm/ATOM ff8630e4f (`lirui/m31-20261208-rebase`);
its NVFP4 cases are not here: this tree's NVFP4 KV runs aiter's
`sparse_pa_nvfp4_{decode,prefill}`, which plans nothing.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

GFX1250_PLAN = 81792


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            base_attention=load("atom.model_ops.base_attention"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
            model=load("atom.models.minimax_m3.model"),
            ulysses_sp=load("atom.distributed.ulysses_sp"),
        )


@pytest.mark.parametrize(
    "rows, kv_heads, want",
    [
        (32768, 4, [(0, 16384), (16384, 32768)]),  # PP4 x TP1 at 32K: 2 plans
        (20448, 4, [(0, 20448)]),  # the old ceiling: one plan
        (20449, 4, [(0, 10225), (10225, 20449)]),
        (32768, 1, [(0, 32768)]),  # TP4: one KV head a rank, unchanged
        (65536, 4, [(0, 16384), (16384, 32768), (32768, 49152), (49152, 65536)]),
        (0, 4, [(0, 0)]),
    ],
)
def test_row_chunks(monkeypatch, m, rows, kv_heads, want):
    ba = m.base_attention
    monkeypatch.setattr(ba, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: GFX1250_PLAN)
    chunks = ba.flydsl_row_chunks(rows, kv_heads)
    assert chunks == want
    assert all((end - start) * kv_heads <= GFX1250_PLAN for start, end in chunks)
    assert [s for s, _ in chunks[1:]] == [e for _, e in chunks[:-1]]


def test_rows_within_the_plan_floor_skip_the_cap(monkeypatch, m):
    """Within aiter's 4096-sequence floor no plan's cap is read (gfx950 has no
    other): the whole call is one range."""
    ba = m.base_attention

    def cap():
        raise AssertionError("the cap is read only past the floor")

    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", cap)
    assert ba.flydsl_row_chunks(1024, 4) == [(0, 1024)]


def _fp8_inputs(rows, kv_heads, group=2, head_dim=128):
    q = torch.randn(rows, kv_heads * group, head_dim, dtype=torch.bfloat16)
    k = torch.zeros(3, kv_heads, 16, 8, 16, dtype=torch.uint8)
    bt = torch.arange(rows * kv_heads * 2, dtype=torch.int32).view(-1, 2)
    ctx = torch.arange(1, rows * kv_heads + 1, dtype=torch.int32)
    return q, k, bt, ctx


@pytest.mark.parametrize("gluon, flydsl", [(False, True), (True, True), (False, False)])
def test_fp8_rows_chunk_only_where_flydsl_is_the_paged_decode(
    monkeypatch, m, gluon, flydsl
):
    """The FP8 path chunks where FlyDSL is the only paged decode (gfx1250,
    ATOM_PA_FLYDSL); gfx950's gluon takes any row count, so it keeps one call
    there, with the step's plan owner, as before."""
    ba, sa = m.base_attention, m.sparse_attn
    monkeypatch.setattr(ba, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(ba, "_flydsl_plan_max_batch", lambda: 8)
    monkeypatch.setattr(sa, "pa_decode_gluon_supports_arch", lambda: gluon)
    monkeypatch.setattr(sa.envs, "ATOM_PA_FLYDSL", flydsl)
    monkeypatch.setattr(sa, "_sparse_pa_ran_on_asm", lambda *_: False)
    bounds = []
    fake = ModuleType("aiter.ops.triton.gluon.pa_decode_gluon")
    fake.get_recommended_splits = (
        lambda *_a, **kw: bounds.append(kw.get("max_context_length")) or 1
    )
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    calls = []
    monkeypatch.setattr(ba, "run_pa_decode", lambda **kw: calls.append(kw))
    rows, kv = 5, 4
    q, k, bt, ctx = _fp8_inputs(rows, kv)
    out = torch.empty_like(q)
    md = SimpleNamespace()
    sa.sparse_pa_per_row(
        q, k, k, bt, ctx, kv, 1.0, out, None, None,
        plan_step_owner=md, plan_cache_owner=md, max_context_length=7,
    )  # fmt: skip
    if gluon or not flydsl:
        assert len(calls) == 1 and calls[0]["plan_step_owner"] is md
        assert calls[0]["q"].shape[0] == rows * kv
        return
    chunks = ba.flydsl_row_chunks(rows, kv)
    assert chunks == [(0, 2), (2, 4), (4, 5)]
    assert len(calls) == len(chunks)
    assert bounds == [7] * len(chunks)  # each chunk's split keeps the caller's bound
    seq_bytes = q.shape[1] // kv * q.shape[2] * q.element_size()
    for kw, (start, end) in zip(calls, chunks):
        # Equal chunks share a plan key: none keeps the step's plan.
        assert kw["plan_step_owner"] is None and kw["plan_cache_owner"] is md
        assert kw["q"].data_ptr() == q.data_ptr() + start * kv * seq_bytes
        assert kw["q"].shape[0] == (end - start) * kv
        assert kw["output"].data_ptr() == out.data_ptr() + start * kv * seq_bytes
        assert torch.equal(kw["context_lens"], ctx[start * kv : end * kv])
        assert torch.equal(kw["block_tables"], bt[start * kv : end * kv])


@pytest.mark.parametrize(
    "max_tokens, shards, kv, error",
    [
        (20448, 1, "fp8", None),  # PP x TP1 within one plan, as before
        (32768, 1, "fp8", None),  # PP x TP1 at 32K: chunked, no longer refused
        (131072, 1, "fp8", None),
        (32768, 4, "fp8", None),  # TP4: one KV head a rank
        (81792, 4, "fp8", None),
        # One KV head over an FP8 KV: its per-token FP8 output does not chunk.
        (81793, 4, "fp8", "lower --max-num-batched-tokens to at most 81792"),
        (131072, 4, "bf16", None),
    ],
)
def test_gfx1250_startup_bounds_only_what_does_not_chunk(
    monkeypatch, m, max_tokens, shards, kv, error
):
    """M3.1 (4 KV heads) on gfx1250 (FlyDSL, no gluon) at PP x TP1 (every KV
    head a rank) and at TP4 (one)."""
    mm = m.model
    monkeypatch.setattr(mm, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(mm.envs, "ATOM_PA_FLYDSL", True)
    monkeypatch.setattr(mm, "_flydsl_arch_supported", lambda: True)
    monkeypatch.setattr(mm, "_flydsl_plan_max_batch", lambda: GFX1250_PLAN)
    monkeypatch.setattr(m.ulysses_sp, "attn_head_shard_size", lambda: shards)
    atom_config = SimpleNamespace(max_num_batched_tokens=max_tokens, kv_cache_dtype=kv)
    model_config = SimpleNamespace(
        num_key_value_heads=4,
        sparse_attention_config={"sparse_attention_freq": [1]},
    )

    def call():
        mm._validate_sparse_flydsl_config(atom_config, model_config)

    if error is None:
        call()
    else:
        with pytest.raises(ValueError, match=error):
            call()
