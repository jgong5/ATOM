# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Paged pooled sparse-indexer dispatch for GLM-5.3-Flash.

Under DCP the pooled keys are sharded a pool at a time (`dcp`): a rank writes
the pools it owns, a decode -- a plain one, a speculative verify's rows and an
MTP draft's -- exchanges each row's local top-k candidates, a prefill gathers
the step's pooled keys, and either hands sparse MLA only the KV slots its own
rank holds, as the DSA indexer's DCP paths do."""

from __future__ import annotations

import torch
from aiter.ops.cache import (
    indexer_k_quant_and_cache,
)

from atom.config import get_current_atom_config
from atom.distributed.dcp_utils import get_dcp_group, get_dcp_rank, get_dcp_world_size
from atom.distributed.pcp_utils import pcp_is_enabled
from atom.model_ops.attention_mla import (
    triton_convert_req_index_to_global_index,
    triton_convert_req_index_to_global_index_dsa_prefill,
)
from atom.model_ops.dcp_ops import (
    dcp_all_gather,
    triton_dcp_sparse_prefill_kv_index,
    triton_filter_and_convert_dcp_index_prefill,
)
from atom.model_ops.indexer import IndexCache, score_topk
from atom.utils import forward_context
from atom.utils.custom_register import direct_register_custom_op

from . import dcp, kpool
from .geometry import pool_plane_width, speculative_verify_enabled


def _kpool_request_index(cu_seqlens_q: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Return the request id for every token in a flat prefill batch."""
    counts = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(counts.shape[0], device=cu_seqlens_q.device, dtype=torch.int64),
        counts,
        output_size=n_tokens,
    )


def _owned_pool_slots(
    pool_bt: torch.Tensor,
    pool_ids: torch.Tensor,
    req_idx: torch.Tensor,
    pool_rows: int,
    dcp_rank: int = 0,
    dcp_world: int = 1,
) -> torch.Tensor:
    """The index-cache slot each closed pool's key goes to on this rank: its
    `kpool.pool_slot_mapping` slot, over a DCP group of `dcp_world` that of
    its local pool where rank `dcp_rank` owns it and ``-1`` (no write) where
    another does (`dcp`)."""
    if dcp_world > 1:
        pool_ids = dcp.owned_local_pools(pool_ids, dcp_rank, dcp_world)
    return kpool.pool_slot_mapping(pool_bt, pool_ids, req_idx, pool_rows)


def _dcp_decode_pools(
    index_rows,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    pool_rows: int,
    select_k: int,
    index_kpool: int,
    stable_topk: bool,
) -> torch.Tensor:
    """`[rows, select_k]` global pool ids each decode row of `index_rows`
    attends, under DCP: every rank scores its own pools (`dcp.local_pool_counts`
    of the row's closed ones, `row_ends`) off the row's own table row
    (`row_tables`), keeps their top `select_k` with their scores, and the group
    all-gathers and merges them (`dcp.merge_pool_candidates`) -- the same
    selection on every rank. A row is a plain decode's request, a speculative
    verify's query token or an MTP draft step's request: the builder publishes
    each one's bound as it does without DCP, over the step's running rows,
    padding included (bound 0), so every rank exchanges the same shape."""
    from aiter.ops.topk import top_k_per_row_decode

    from atom.model_ops.indexer.score import _fp8_paged_mqa_logits

    rank, world = get_dcp_rank(), get_dcp_world_size()
    max_model_len = get_current_atom_config().max_model_len
    width = dcp.local_pool_plane_width(
        pool_plane_width(max_model_len, index_kpool), world
    )
    closed = index_rows.row_ends
    rows = closed.shape[0]
    local_ends = dcp.local_pool_counts(closed, rank, world).to(torch.int32)
    logits = torch.empty(rows, width, dtype=torch.float32, device=q_fp8.device)
    _fp8_paged_mqa_logits(
        q_fp8[:rows].unsqueeze(1),
        kv_cache.unsqueeze(-2),
        weights[:rows],
        logits,
        local_ends,
        index_rows.row_tables[:rows],
        width,
        KVBlockSize=pool_rows,
        Preshuffle=True,
    )
    local_ids = torch.empty(rows, select_k, dtype=torch.int32, device=logits.device)
    scores = torch.empty(rows, select_k, dtype=torch.float32, device=logits.device)
    top_k_per_row_decode(
        logits,
        1,
        local_ends,
        local_ids,
        rows,
        logits.stride(0),
        logits.stride(1),
        select_k,
        stable=stable_topk,
        values=scores,
    )
    gathered = dcp_all_gather(
        get_dcp_group(), dcp.pack_pool_candidates(scores, local_ids, rank, world), -1
    )
    return dcp.merge_pool_candidates(gathered, world, select_k)


def _dcp_owned_selection(
    attn_metadata,
    selected: torch.Tensor,
    batch_ids: torch.Tensor,
    block_tables: torch.Tensor,
    block_size: int,
    topk_out_width: int,
    transport=None,
) -> None:
    """Hand sparse MLA a DCP step's selection, `[rows, topk_out_width]`
    positions in each row's request -- row r's table row `batch_ids[r]` of
    `block_tables` -- as the DSA indexer's DCP paths do: the KV slots this
    rank holds, packed at `dcp_sparse_kv_indptr`; or, a prefill on the "kv"
    transport (`transport`), every selected position as a row of the
    gathered KV."""
    rows = selected.shape[0]
    interleave = get_current_atom_config().dcp_config.interleave_size
    if transport is not None:
        triton_dcp_sparse_prefill_kv_index(
            attn_metadata.sparse_kv_indptr[: rows + 1],
            batch_ids,
            selected,
            transport,
            get_dcp_world_size(),
            out=attn_metadata.sparse_kv_indices,
            NUM_TOPK_TOKENS=topk_out_width,
            cp_kv_cache_interleave_size=interleave,
        )
        return
    triton_filter_and_convert_dcp_index_prefill(
        attn_metadata.sparse_kv_indptr[: rows + 1],
        batch_ids,
        selected,
        block_tables,
        get_dcp_rank(),
        get_dcp_world_size(),
        block_size,
        out_kv_indptr=attn_metadata.dcp_sparse_kv_indptr,
        owned_counts=attn_metadata.dcp_owned_counts,
        NUM_TOPK_TOKENS=topk_out_width,
        out=attn_metadata.sparse_kv_indices,
        cp_kv_cache_interleave_size=interleave,
    )


def _dcp_speculative_kpool_indexer(
    attn_metadata,
    index_rows,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    weights: torch.Tensor,
    compress_ape: torch.Tensor,
    history: torch.Tensor,
    state_slot_idx_in: torch.Tensor,
    state_slot_idx: torch.Tensor,
    positions: torch.Tensor,
    index_kpool: int,
    topk_tokens: int,
    topk_out_width: int,
    scale_fmt: str,
    stable_topk: bool,
) -> None:
    """The pooled indexer of a speculative step under DCP -- a verify's query
    rows, an MTP draft step's on the verify's stream or a row a request after
    it: the pool each row closes written by its owner alone and the history
    ring kept alike on every rank (`write_speculative_pools`); then each row,
    to the bound the builder publishes as it does without DCP (`index_rows`),
    scores its rank's pools and the group exchanges the candidates
    (`_dcp_decode_pools`); every rank expands the same selection to the
    row's positions with its tail and keeps the KV slots it holds, a row a
    table row (`index_rows.row_tables`)."""
    from .speculative import write_speculative_pools

    block_size = get_current_atom_config().kv_cache_block_size
    pool_rows = block_size // index_kpool
    pooled_cache, _ = write_speculative_pools(
        attn_metadata,
        kv_cache,
        k,
        gate_score,
        compress_ape,
        history,
        state_slot_idx_in,
        state_slot_idx,
        positions,
        index_kpool,
        block_size,
        scale_fmt,
        get_dcp_rank(),
        get_dcp_world_size(),
    )
    rows = index_rows.row_ends.shape[0]
    pool_topk = _dcp_decode_pools(
        index_rows,
        q_fp8,
        weights,
        pooled_cache,
        pool_rows,
        topk_tokens // index_kpool,
        index_kpool,
        stable_topk,
    )
    # -1 past what the expansion writes: the owned-slot filter scans the
    # whole width.
    selected = torch.full(
        (rows, topk_out_width), -1, dtype=torch.int32, device=q_fp8.device
    )
    kpool.expand_pools_and_append_tail(
        pool_topk,
        positions[:rows].to(torch.int32) + 1,
        index_kpool,
        out=selected,
    )
    _dcp_owned_selection(
        attn_metadata,
        selected,
        torch.arange(rows, device=q_fp8.device, dtype=torch.int32),
        index_rows.row_tables,
        block_size,
        topk_out_width,
    )


def _kpool_write_completed_pools(
    kv_cache: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    positions: torch.Tensor,
    pool_bt: torch.Tensor,
    req_idx: torch.Tensor,
    compress_ape: torch.Tensor,
    index_kpool: int,
    head_dim: int,
    scale_fmt: str,
    pool_rows: int,
    chunk_start: torch.Tensor | None = None,
    tail_cache: torch.Tensor | None = None,
    state_slot_idx_in: torch.Tensor | None = None,
    state_slot_idx: torch.Tensor | None = None,
    dcp_rank: int = 0,
    dcp_world: int = 1,
) -> None:
    """Compress and publish pools that close in this prefill batch: over a
    DCP group of `dcp_world`, the ones rank `dcp_rank` owns."""
    n = k.shape[0]
    if n == 0:
        return

    rows = torch.arange(n, device=k.device)
    offsets = torch.arange(index_kpool, device=k.device)
    gather_idx = (
        (rows - (index_kpool - 1)).clamp_min(0)[:, None] + offsets[None, :]
    ).clamp_max(n - 1)
    pool_k, pool_gate = k[gather_idx], gate_score[gather_idx]

    if chunk_start is not None:
        abs_slot = (
            positions.to(torch.int64)[:, None] - (index_kpool - 1) + offsets[None, :]
        )
        from_tail = abs_slot < chunk_start[req_idx][:, None]
        read_slots = state_slot_idx if state_slot_idx_in is None else state_slot_idx_in
        safe_slots = read_slots[req_idx].clamp_min(0)[:, None]
        # The tail holds position `p` at row `p % ROWS`; ROWS exceeds the pool
        # size when it doubles as the speculative history ring. Index the
        # [n, POOL] rows directly: `tail_cache[safe_slots]` would copy each
        # token's whole [2, ROWS, D] ring first.
        stash_rows = abs_slot.clamp_min(0) % tail_cache.shape[-2]
        pool_k = torch.where(
            from_tail[..., None], tail_cache[safe_slots, 0, stash_rows], pool_k
        )
        pool_gate = torch.where(
            from_tail[..., None], tail_cache[safe_slots, 1, stash_rows], pool_gate
        )

    pooled = kpool.pool_and_rotate(pool_k, pool_gate, compress_ape)
    abs_pos = positions.to(torch.int64)
    closes = abs_pos % index_kpool == index_kpool - 1
    if state_slot_idx is not None:
        closes &= state_slot_idx[req_idx] >= 0
    slots = _owned_pool_slots(
        pool_bt,
        torch.where(
            closes,
            abs_pos // index_kpool,
            torch.full_like(abs_pos, -1),
        ),
        req_idx,
        pool_rows,
        dcp_rank,
        dcp_world,
    )
    indexer_k_quant_and_cache(
        pooled,
        kv_cache,
        slots,
        head_dim,
        scale_fmt,
        preshuffle=True,
    )


def _sparse_attn_indexer_kpool(
    hidden_states: torch.Tensor,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    weights: torch.Tensor,
    compress_ape: torch.Tensor,
    tail_cache: torch.Tensor,
    state_slot_idx_in: torch.Tensor,
    state_slot_idx: torch.Tensor,
    positions: torch.Tensor,
    sparse_kv_indices_buffer: torch.Tensor,
    dcp_sparse_kv_indptr_buffer: torch.Tensor,
    dcp_owned_counts_buffer: torch.Tensor,
    topk_tokens: int,
    index_kpool: int,
    head_dim: int,
    mtp: bool,
    topk_out_width: int,
    scale_fmt: str,
    stable_topk: bool,
) -> torch.Tensor:
    """Run pooled sparse top-k and update its cache/index side buffers.

    `mtp`: an MTP layer, whose `positions` run one behind the step's, so its
    prefill rows close their pools a token later (`mtp_index_rows`). Under
    DCP the selection goes out as this rank's KV slots, at
    `dcp_sparse_kv_indptr_buffer` with `dcp_owned_counts_buffer` (`dcp`)."""
    fwd = forward_context.get_forward_context()
    attn_metadata = fwd.attn_metadata
    context = fwd.context
    result = weights.to(dtype=torch.float32, copy=True)
    if context.is_dummy_run:
        return result

    if pcp_is_enabled():
        raise NotImplementedError("GLM-5.3 kpool does not support PCP; use pcp=1")
    dcp_rank, dcp_world = get_dcp_rank(), get_dcp_world_size()
    # The explicit scheduler field lives on the nested GDN metadata today. The
    # ragged-query condition remains a fallback for other metadata builders.
    gdn_metadata = getattr(attn_metadata, "gdn_metadata", None)
    is_speculative_verify = speculative_verify_enabled(
        is_prefill=context.is_prefill,
        num_spec_decodes=getattr(gdn_metadata, "num_spec_decodes", 0),
        max_seqlen_q=attn_metadata.max_seqlen_q,
    )
    if is_speculative_verify and dcp_world > 1:
        _dcp_speculative_kpool_indexer(
            attn_metadata,
            attn_metadata.mtp_index_rows if mtp else attn_metadata.index_rows,
            kv_cache,
            q_fp8,
            k,
            gate_score,
            weights,
            compress_ape,
            tail_cache,
            state_slot_idx_in,
            state_slot_idx,
            positions,
            index_kpool,
            topk_tokens,
            topk_out_width,
            scale_fmt,
            stable_topk,
        )
        return result
    if is_speculative_verify:
        from .speculative import run_speculative_kpool_indexer

        run_speculative_kpool_indexer(
            attn_metadata,
            attn_metadata.mtp_index_rows if mtp else attn_metadata.index_rows,
            kv_cache,
            q_fp8,
            k,
            gate_score,
            weights,
            compress_ape,
            tail_cache,
            state_slot_idx_in,
            state_slot_idx,
            positions,
            attn_metadata.sparse_kv_indices,
            index_kpool,
            topk_tokens,
            topk_out_width,
            get_current_atom_config().kv_cache_block_size,
            scale_fmt,
            stable_topk,
        )
        return result

    device = hidden_states.device
    block_size = get_current_atom_config().kv_cache_block_size
    pool_rows = block_size // index_kpool
    kv_cache = kv_cache.view(-1, pool_rows, kv_cache.shape[-1])
    pool_bt = attn_metadata.block_tables
    select_k = topk_tokens // index_kpool
    n_tokens = hidden_states.shape[0]
    topk_indices = torch.full(
        (n_tokens, topk_out_width),
        -1,
        dtype=torch.int32,
        device=device,
    )

    if context.is_prefill:
        cu_q = attn_metadata.cu_seqlens_q
        req_idx = _kpool_request_index(cu_q, n_tokens)
        chunk_start = None
        if attn_metadata.has_cached:
            cu_k = attn_metadata.cu_seqlens_k
            nreq = cu_q.shape[0] - 1
            chunk_start = (cu_k[1 : nreq + 1] - cu_k[:nreq]).to(torch.int64) - (
                cu_q[1:] - cu_q[:-1]
            ).to(torch.int64)

        _kpool_write_completed_pools(
            kv_cache,
            k,
            gate_score,
            positions,
            pool_bt,
            req_idx,
            compress_ape,
            index_kpool,
            head_dim,
            scale_fmt,
            pool_rows,
            chunk_start=chunk_start,
            tail_cache=tail_cache,
            state_slot_idx_in=state_slot_idx_in,
            state_slot_idx=state_slot_idx,
            dcp_rank=dcp_rank,
            dcp_world=dcp_world,
        )
        kpool.kpool_seed_tail(
            tail_cache,
            k,
            gate_score,
            positions,
            cu_q,
            state_slot_idx,
            index_kpool,
            slot_idx_in=state_slot_idx_in,
        )
        # The builder publishes no rows below index_topk (every pool is then
        # selected and prefill runs dense) or before any request closed a pool.
        rows = attn_metadata.mtp_index_rows if mtp else attn_metadata.index_rows
        if rows is None:
            return result
        # Under DCP the rows carry every rank's shard of the keys
        # (`ConcatKeys.dcp`) and this rank's share of the rows (`RowSplit`):
        # each rank scores its share and the selections are all-gathered, so
        # the output runs past `n_tokens` to whole slots.
        pool_topk = score_topk(
            q_fp8,
            weights,
            IndexCache(kv_cache, None, pool_rows),
            rows,
            topk=select_k,
            stable=stable_topk,
        )
        kpool.expand_pools_and_append_tail(
            pool_topk[:n_tokens],
            positions.to(torch.int32) + 1,
            index_kpool,
            out=topk_indices,
        )
        if dcp_world > 1:
            _dcp_owned_selection(
                attn_metadata,
                topk_indices,
                attn_metadata.batch_id_per_q_token[:n_tokens],
                attn_metadata.block_tables,
                block_size,
                topk_out_width,
                transport=attn_metadata.dcp_sparse_prefill_kv,
            )
            return result
        triton_convert_req_index_to_global_index_dsa_prefill(
            attn_metadata.sparse_cu_seqlens_q,
            attn_metadata.sparse_kv_indptr,
            attn_metadata.batch_id_per_q_token,
            topk_indices,
            attn_metadata.block_tables,
            attn_metadata.cu_seqlens_k,
            PAGE_SIZE=block_size,
            NUM_TOPK_TOKENS=topk_out_width,
            BLOCK_N=128,
            out=attn_metadata.sparse_kv_indices,
        )
        return result

    bs = context.scheduled_bs
    pos = positions[:bs].to(torch.int64)
    pooled = kpool.kpool_decode_stash_and_pool(
        tail_cache,
        k[:bs],
        gate_score[:bs],
        positions[:bs],
        state_slot_idx,
        compress_ape,
        index_kpool,
        slot_idx_in=state_slot_idx_in,
    )
    closes = ((pos % index_kpool) == (index_kpool - 1)) & (state_slot_idx[:bs] >= 0)
    pool_ids = torch.where(
        closes,
        pos // index_kpool,
        torch.full_like(pos, -1),
    )
    slots = _owned_pool_slots(
        pool_bt,
        pool_ids,
        torch.arange(bs, device=device, dtype=torch.int64),
        pool_rows,
        dcp_rank,
        dcp_world,
    )
    indexer_k_quant_and_cache(
        pooled,
        kv_cache,
        slots,
        head_dim,
        scale_fmt,
        preshuffle=True,
    )

    if dcp_world > 1:
        # Every running row, padding included, as the attention reads them:
        # the builder publishes a DCP decode's rows that wide.
        index_rows = attn_metadata.index_rows
        rows = index_rows.row_ends.shape[0]
        pool_topk = _dcp_decode_pools(
            index_rows,
            q_fp8,
            weights,
            kv_cache,
            pool_rows,
            select_k,
            index_kpool,
            stable_topk,
        )
        kpool.expand_pools_and_append_tail(
            pool_topk,
            attn_metadata.context_lens[:rows].to(torch.int32),
            index_kpool,
            out=topk_indices[:rows],
        )
        _dcp_owned_selection(
            attn_metadata,
            topk_indices[:rows],
            torch.arange(rows, device=device, dtype=torch.int32),
            index_rows.row_tables,
            block_size,
            topk_out_width,
        )
        return result

    pool_topk = score_topk(
        q_fp8[:bs],
        weights[:bs],
        IndexCache(kv_cache, None, pool_rows),
        attn_metadata.index_rows,
        topk=select_k,
        stable=stable_topk,
    )
    kpool.expand_pools_and_append_tail(
        pool_topk,
        attn_metadata.context_lens[:bs].to(torch.int32),
        index_kpool,
        out=topk_indices[:bs],
    )

    triton_convert_req_index_to_global_index(
        attn_metadata.cu_seqlens_q,
        attn_metadata.kv_indptr,
        attn_metadata.sparse_kv_indptr,
        attn_metadata.kv_indices,
        topk_indices,
        NUM_TOPK_TOKENS=topk_out_width,
        out=attn_metadata.sparse_kv_indices,
    )
    return result


def _sparse_attn_indexer_kpool_fake(
    hidden_states: torch.Tensor,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor,
    gate_score: torch.Tensor,
    weights: torch.Tensor,
    compress_ape: torch.Tensor,
    tail_cache: torch.Tensor,
    state_slot_idx_in: torch.Tensor,
    state_slot_idx: torch.Tensor,
    positions: torch.Tensor,
    sparse_kv_indices_buffer: torch.Tensor,
    dcp_sparse_kv_indptr_buffer: torch.Tensor,
    dcp_owned_counts_buffer: torch.Tensor,
    topk_tokens: int,
    index_kpool: int,
    head_dim: int,
    mtp: bool,
    topk_out_width: int,
    scale_fmt: str,
    stable_topk: bool,
) -> torch.Tensor:
    return torch.empty_like(weights, dtype=torch.float32)


# The selection buffers are declared mutated so a compiled graph orders the
# write before every sparse MLA layer's read; under DCP the compact offsets
# and owned counts are written too, as `sparse_attn_indexer` declares them.
direct_register_custom_op(
    op_name="sparse_attn_indexer_kpool",
    op_func=_sparse_attn_indexer_kpool,
    mutates_args=[
        "sparse_kv_indices_buffer",
        "dcp_sparse_kv_indptr_buffer",
        "dcp_owned_counts_buffer",
        "tail_cache",
        "kv_cache",
    ],
    fake_impl=_sparse_attn_indexer_kpool_fake,
)
