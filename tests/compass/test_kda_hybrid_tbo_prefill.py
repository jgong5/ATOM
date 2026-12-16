# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A KDA + MLA hybrid's prefill split for two-batch overlap (GLM-5.3-Flash):
each micro-batch's linear-attention state metadata, cut from the step's
(`gdn_attn.ubatch_prefill_gdn_metadata`, `GDNStateMixin.finish_ubatch_prefill`),
and its pooled indexer's rows per micro-batch
(`AiterMLAMetadataBuilder._stage_prefill_pool_rows`).

A toy recurrence stands in for the KDA kernels and reads exactly the fields
they read (`KimiKDAAttention._forward_impl`): each request's tokens through
`non_spec_query_start_loc`, its initial state from
`non_spec_state_indices_in_tensor` where `has_initial_state`, its final state
into `non_spec_state_indices_tensor`. Run over the two micro-batches in
order, as `TBOContext` orders their layers, it leaves every slot and every
token where the unsplit step does: a cut request's second part resumes the
state its first part left, not the fork source the first part read.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_prefill_host_reads import gdn_attn  # importable with no device

from atom.model_ops.attentions.token_layout.batch_ids import build_cu_seqlens
from atom.model_ops.attentions.token_layout.prefill import PrefillBatch
from atom.utils.tbo.ubatch_splitting import cut_prefill_ubatches

#: Three prefill requests: query lengths, cached prefixes, the slots they
#: write and the slots they read (request 1 resumes a prefix-cache
#: checkpoint forked from slot 6).
LENGTHS = np.array([5, 7, 4], dtype=np.int32)
CACHED = np.array([0, 3, 0], dtype=np.int32)
WRITE = [4, 9, 2]
READ = [4, 6, 2]
SLOTS = 12


def _metadata(write, read, cu, cached, *, fork=True, replayssm=False):
    """A prefill step's GDN metadata as `prepare_gdn_metadata` builds it."""
    n = len(write)
    write = torch.tensor(write, dtype=torch.int32)
    read = torch.tensor(read, dtype=torch.int32)
    has_initial_state = torch.tensor(cached) > 0
    return gdn_attn.GDNAttentionMetadata(
        num_prefills=n,
        num_prefill_tokens=int(cu[-1]),
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=int(cu[-1]),
        has_initial_state=has_initial_state,
        non_spec_query_start_loc=torch.tensor(cu, dtype=torch.int32),
        non_spec_state_indices_tensor=write,
        non_spec_state_indices_in_tensor=read,
        no_initial_state=~has_initial_state,
        non_spec_state_indices_i64=write.long(),
        non_spec_state_indices_in_i64=read.long(),
        has_state_fork=fork,
        replayssm=replayssm,
        slot_idx=write if replayssm else None,
    )


def _split():
    """The step, its micro-batches (`cut_prefill_ubatches`), each with its
    batch (`PrefillBatch.cut`) and the attention metadata
    `stage_ubatch_prefill` stages for it: the query layout and, where a
    request resumes, the cached lengths."""
    cu = np.zeros(len(LENGTHS) + 1, dtype=np.int32)
    np.cumsum(LENGTHS, out=cu[1:])
    prefill = PrefillBatch(
        context_lens=CACHED + LENGTHS,
        seqlens_q=LENGTHS,
        block_tables=[[0]] * len(LENGTHS),
    )
    slices = cut_prefill_ubatches(len(LENGTHS), LENGTHS, int(cu[-1]))
    ubatches = []
    for ub in slices:
        batch = prefill.cut(ub.request_slice, ub.scheduled_token_slice, cu)
        ub_cu = np.zeros(ub.running_bs + 1, dtype=np.int32)
        build_cu_seqlens(batch.seqlens_q, ub.running_bs, out=ub_cu)
        cached = batch.cached_lens
        attn = SimpleNamespace(
            cu_seqlens_q=torch.from_numpy(ub_cu),
            num_cached_tokens=torch.from_numpy(cached) if (cached > 0).any() else None,
        )
        ubatches.append((ub, batch, attn))
    return cu, ubatches


def _recur(md, x, state):
    """The toy KDA: a decayed sum over each request's tokens, from its read
    slot's state where it has one, its last state into its write slot;
    returns the per-token output."""
    out = torch.zeros(md.num_actual_tokens)
    cu = md.non_spec_query_start_loc.tolist()
    for i in range(md.num_prefills):
        s = state[md.non_spec_state_indices_in_tensor[i]].clone()
        if not md.has_initial_state[i]:
            s.zero_()
        for t in range(cu[i], cu[i + 1]):
            s = 0.5 * s + x[t]
            out[t] = s
        state[md.non_spec_state_indices_tensor[i]] = s
    return out


@pytest.fixture
def conv_metadata(monkeypatch):
    """The causal-conv program map is a device kernel's: record what each
    micro-batch asks it for."""
    asked = []

    def record(query_start_loc, num_tokens):
        asked.append((query_start_loc.tolist(), num_tokens))
        return {"tot": num_tokens}, None, None

    monkeypatch.setattr(gdn_attn, "compute_causal_conv1d_metadata", record)
    return asked


def _cut(step, ubatches):
    stop, cut = 0, []
    for ub, batch, attn in ubatches:
        cut.append(
            gdn_attn.ubatch_prefill_gdn_metadata(
                step,
                ub.request_slice,
                attn,
                batch.scheduled_tokens,
                ub.running_tokens,
                resumes=ub.request_slice.start < stop,
            )
        )
        stop = ub.request_slice.stop
    return cut


def test_each_micro_batch_gets_its_requests_slots_and_a_cut_request_resumes(
    conv_metadata,
):
    cu, ubatches = _split()
    step = _metadata(WRITE, READ, cu, CACHED)
    first, second = _cut(step, ubatches)

    # 16 tokens cut at 8: request 0 and request 1's first 3 tokens, then
    # request 1's last 4 and request 2.
    assert [ub.request_slice for ub, _, _ in ubatches] == [slice(0, 2), slice(1, 3)]
    assert first.non_spec_state_indices_tensor.tolist() == [4, 9]
    assert first.non_spec_state_indices_in_tensor.tolist() == [4, 6]
    assert first.has_initial_state.tolist() == [False, True]
    assert first.non_spec_query_start_loc.tolist() == [0, 5, 8]
    # The second part of request 1 reads the slot its first part wrote, not
    # the checkpoint the first part forked from.
    assert second.non_spec_state_indices_tensor.tolist() == [9, 2]
    assert second.non_spec_state_indices_in_tensor.tolist() == [9, 2]
    assert second.has_initial_state.tolist() == [True, False]
    assert second.non_spec_query_start_loc.tolist() == [0, 4, 8]
    for md in (first, second):
        assert (md.num_prefills, md.num_actual_tokens) == (2, 8)
        assert md.num_prefill_tokens == 8
        assert md.no_initial_state.tolist() == (~md.has_initial_state).tolist()
        assert md.non_spec_state_indices_i64.dtype == torch.int64
        assert md.non_spec_state_indices_in_i64.tolist() == (
            md.non_spec_state_indices_in_tensor.tolist()
        )
        assert md.nums_dict == {"tot": 8}
    # Each micro-batch's conv program map over its own query layout.
    assert conv_metadata == [([0, 5, 8], 8), ([0, 4, 8], 8)]
    # The step's metadata is left as it was.
    assert step.non_spec_state_indices_in_tensor.tolist() == READ


def test_the_two_micro_batches_in_order_end_where_the_unsplit_step_does(
    conv_metadata,
):
    cu, ubatches = _split()
    step = _metadata(WRITE, READ, cu, CACHED)
    x = torch.arange(1.0, 17.0)
    pool = torch.rand(SLOTS)

    whole = pool.clone()
    expected = _recur(step, x, whole)
    split = pool.clone()
    outputs = []
    for (ub, _, _), md in zip(ubatches, _cut(step, ubatches)):
        outputs.append(_recur(md, x[ub.token_slice], split))

    assert torch.equal(torch.cat(outputs), expected)
    assert torch.equal(split, whole)


def test_without_a_fork_a_micro_batch_reads_the_step_s_own_rows(conv_metadata):
    cu, ubatches = _split()
    step = _metadata(WRITE, WRITE, cu, CACHED, fork=False)
    second = _cut(step, ubatches)[1]

    # No copy: the read slots are a view of the step's.
    read = second.non_spec_state_indices_in_tensor
    assert read.tolist() == [9, 2]
    assert read.untyped_storage().data_ptr() == (
        step.non_spec_state_indices_in_tensor.untyped_storage().data_ptr()
    )


def test_replayssm_addresses_each_micro_batch_s_own_slots(conv_metadata):
    cu, ubatches = _split()
    step = _metadata(WRITE, READ, cu, CACHED, replayssm=True)
    first, second = _cut(step, ubatches)

    assert first.replayssm and second.replayssm
    assert first.slot_idx.tolist() == [4, 9]
    assert second.slot_idx.tolist() == [9, 2]


def test_a_step_with_midstep_checkpoints_is_not_split(conv_metadata):
    cu, ubatches = _split()
    step = _metadata(WRITE, READ, cu, CACHED)
    step.ssm_checkpoints = {"rows": torch.zeros(1)}

    with pytest.raises(RuntimeError, match="midstep state checkpoints"):
        _cut(step, ubatches)


class _Staged:
    """The attention builder below the mixin: it finishes each micro-batch's
    attention metadata (`AttentionMetadataBuilder.finish_ubatch_prefill`)."""

    def finish_ubatch_prefill(self, batch, attn_metadata, ubatches, pcp_groups):
        self.finished = len(ubatches)


class _Builder(gdn_attn.GDNStateMixin, _Staged):
    pass


@pytest.mark.parametrize("with_state", [True, False])
def test_the_builder_hangs_each_micro_batch_its_cut(conv_metadata, with_state):
    cu, ubatches = _split()
    step = _metadata(WRITE, READ, cu, CACHED) if with_state else None
    attn_metadata = SimpleNamespace(
        gdn_metadata=step, ubatches=[attn for _, _, attn in ubatches]
    )
    builder = object.__new__(_Builder)

    builder.finish_ubatch_prefill(
        None, attn_metadata, [(ub, batch) for ub, batch, _ in ubatches], None
    )

    assert builder.finished == 2
    cut = [attn.gdn_metadata for attn in attn_metadata.ubatches]
    if not with_state:
        # A prefill with no request (`finish_prefill`) has no state to cut.
        assert cut == [None, None]
        return
    assert [md.non_spec_state_indices_in_tensor.tolist() for md in cut] == [
        [4, 6],
        [9, 2],
    ]


# ---- the pooled indexer's rows, per micro-batch ---------------------------

KPOOL = 4


def _aiter_mla():
    """`aiter_mla`, imported with no device: aiter's Triton helpers probe the
    arch at import, and nothing here launches a kernel, so they are lent one
    (`test_prefill_host_reads`)."""
    from aiter.ops.triton.utils._triton import arch_info

    lent = arch_info._CACHED_ARCH is None
    if lent:
        arch_info._CACHED_ARCH = "gfx950"
    try:
        from atom.model_ops.attentions import aiter_mla
    finally:
        if lent:
            arch_info._CACHED_ARCH = None
    return aiter_mla


def _pool_rows(context: int, query: int, row_ends):
    """`_stage_prefill_pool_rows` for one request resuming a cached prefix,
    `context` keys after its `query` new tokens, over host buffers: its
    closed pools, and each query row's end in them."""
    builder_cls = _aiter_mla().AiterMLAMetadataBuilder
    host = np.zeros(2 + 3 * len(row_ends), dtype=np.int32)
    var = {
        "cu_seqlens_q": SimpleNamespace(np=np.array([0, query], dtype=np.int32)),
        "cu_seqlens_k": SimpleNamespace(np=np.array([0, context], dtype=np.int32)),
        "index_pool_rows": SimpleNamespace(np=host),
    }
    builder = SimpleNamespace(
        index_kpool=KPOOL,
        _pool_row_slices=builder_cls._pool_row_slices,
        model_runner=SimpleNamespace(forward_vars=var),
    )
    staged = builder_cls._stage_prefill_pool_rows(
        builder,
        1,
        1,
        np.asarray(row_ends, dtype=np.int32),
        True,
        SimpleNamespace(set_counts=lambda counts: None),
        "",
    )
    _, _, ends, _ = builder_cls._pool_row_slices(1, len(row_ends))
    return staged.pools, host[ends].tolist()


def test_a_cut_request_s_second_part_scores_the_pools_its_first_part_closed():
    # One request of 10 new tokens on 6 cached, cut after its 5th new token
    # (`PrefillBatch.cut`): each part's query rows see their own positions'
    # keys, 7..11 and 12..16 (`_stage_prefill_batch`'s sparse counts).
    cached, first, rest = 6, 5, 5
    whole = _pool_rows(cached + first + rest, first + rest, range(7, 17))
    one = _pool_rows(cached + first, first, range(7, 12))
    two = _pool_rows(cached + first + rest, rest, range(12, 17))

    # The first part's context ends at the cut: 11 keys, 2 closed pools; the
    # second's counts the first part as history: all 4, as unsplit.
    assert (one[0], two[0], whole[0]) == (2, 4, 4)
    # Every query row ends on the pools it ends on unsplit.
    assert one[1] + two[1] == whole[1] == [k // KPOOL for k in range(7, 17)]
