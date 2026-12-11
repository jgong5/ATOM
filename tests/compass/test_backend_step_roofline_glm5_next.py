# SPDX-License-Identifier: MIT
"""The step roofline over GLM-5-Next's (GLM-5.3-Flash's) own forms (#4186): its
sparse MLA, each query on its top k keys, a decode and a prefill past the top
k on the latent kernel, the prefill's up-projection absorbed as a decode's; a
prefill at or below the top k dense, as MLA's; the k-pool indexer's scoring
and pooled keys, a dense prefill's pooled keys alone, and over a decode
context-parallel group its shard and candidate exchange; and its fp32 router
gate.

Each is checked against a count by hand, on a machine with no kernel floor,
once memory-bound and once compute-bound (`test_backend_step_roofline_v4`).
"""

import pytest
from test_backend_step_roofline_mla import MLA
from test_backend_step_roofline_v4 import BOUND, _module, _price, view

from atom.compass.backends import BatchView, RequestShape
from atom.compass.backends.step_roofline import Module
from atom.compass.backends.work import Work, allgather, gemm

#: The top k each query attends, past which a prefill runs sparse.
TOP = 6


def absorbed(rows: int) -> Work:
    """An absorbed up-projection's two GEMMs over `rows` rows, one weight a
    head of two: no-rope 6 into latent 8, latent 8 out to value 5, at fp8."""
    head = gemm(rows, 8, 6, "fp8", "fp8") + gemm(rows, 5, 8, "fp8", "fp8")
    return head + head


def _modules(top=TOP):
    sparse = (top,) if top else ()
    attn = Module("attn", "mla_attention", MLA, "fp8", sparse=sparse)
    up = Module("up", "mla_up", (2, 6, 5, 8), "fp8", act="fp8", sparse=sparse)
    return [attn, up]


def _latent(keys: int, tokens: int, read: int) -> Work:
    """MLA's latent kernel: four kernel heads score `keys` keys at 8 + 4 and
    sum values at 8; Q of `tokens` tokens and `read` entries at a byte, the
    latent output in bf16."""
    moved = tokens * 4 * 12 + read * 12 + tokens * 4 * 8 * 2
    return Work({"fp8": keys * 4 * (2 * 12 + 2 * 8)}, moved)


@BOUND
def test_a_sparse_decode_reads_each_query_s_top_k_by_hand(spec):
    rows = [(1, 10, True), (2, 5, True)]
    step = BatchView(tuple(RequestShape(*r) for r in rows), capture_rung=4)
    # The query at 10 scores its top 6 keys, those at 4 and 5 every key they
    # see; the first request reads 6 entries, the second its 5. The graph's 4
    # rows of 2 tokens absorb the up-projection, as MLA's.
    by_name = _price(_modules(), step, spec)

    assert by_name["roofline.mla_attention"] == pytest.approx(
        _module(_latent(6 + 4 + 5, 3, 6 + 5), spec)
    )
    assert by_name["roofline.mla_up"] == pytest.approx(_module(absorbed(7), spec))


@BOUND
def test_a_prefill_past_the_top_k_runs_the_latent_kernel_by_hand(spec):
    # A key count of 9 above the top k of 6 runs the step sparse: each of the
    # 7 queries a row of the latent kernel, the first request's 4 at 6 keys
    # each, the second's at 1, 2 and 3; the first reads its top 6 entries,
    # the second its 3. The up-projection absorbed over the 7 new rows.
    by_name = _price(_modules(), view((4, 9, False), (3, 3, False)), spec)

    assert by_name["roofline.mla_attention"] == pytest.approx(
        _module(_latent(4 * 6 + 1 + 2 + 3, 7, 6 + 3), spec)
    )
    assert by_name["roofline.mla_up"] == pytest.approx(_module(absorbed(7), spec))


@BOUND
def test_a_prefill_within_the_top_k_runs_dense_as_mla_does(spec):
    # No row sees more keys than the top k: top-k selects every key, and ATOM
    # runs the prefill dense, up-projecting each context.
    step = view((4, 4, False), (3, 6, False))
    assert _price(_modules(), step, spec) == _price(_modules(top=0), step, spec)


#: The k-pool indexer: two heads of 8, one pooled key a 4 tokens, at fp8.
INDEXER = Module("indexer", "kpool_index", (2, 8, 4, TOP), "fp8")


@BOUND
def test_the_k_pool_indexer_by_hand(spec):
    # A prefill past the top k scores its queries. The first request's 6 new
    # queries at 5..10 see 1, 1, 1, 2, 2, 2 pooled keys, the second's at 1..3
    # none: 9 scores. Its 2 pooled keys are read once and the one it
    # completes (10 // 4 - 4 // 4) written once; each of the 9 tokens reads
    # its fp8 query and its bf16 key and pooling gate.
    moved = 2 * 8 + 9 * (2 * 8 + 2 * 8 * 2) + 1 * 8
    by_hand = Work({"fp8": 2 * 2 * 8 * 9}, moved)
    prefill = view((6, 10, False), (3, 3, False))
    assert _price([INDEXER], prefill, spec)["roofline.kpool_index"] == pytest.approx(
        _module(by_hand, spec)
    )
    # Two decode rows at 9: 2 pooled keys each scored and read, none completed.
    decode = view((1, 9, True), (1, 9, True))
    by_hand = Work({"fp8": 2 * 2 * 8 * 4}, 4 * 8 + 2 * (2 * 8 + 2 * 8 * 2))
    assert _price([INDEXER], decode, spec)["roofline.kpool_index"] == pytest.approx(
        _module(by_hand, spec)
    )


@BOUND
def test_a_prefill_within_the_top_k_writes_pools_and_scores_none_by_hand(spec):
    # No row sees more keys than the top k: ATOM stages no index rows, so the
    # indexer only pools. Each of the 7 tokens reads its bf16 key and pooling
    # gate; the first request completes one pool (6 // 4 - 2 // 4), written
    # once. No query is read or scored.
    step = view((4, 6, False), (3, 3, False))
    by_hand = Work({}, 7 * 2 * 8 * 2 + 1 * 8)
    assert _price([INDEXER], step, spec)["roofline.kpool_index"] == pytest.approx(
        _module(by_hand, spec)
    )


@BOUND
def test_an_fp32_gate_runs_at_the_bf16_rate_on_fp32_bytes(spec):
    # GLM-5-Next's router, 288 experts over a width of 32: 3 tokens in fp32,
    # the weight and the logits in fp32, its products at the bf16 rate.
    gate = Module("gate", "gemm", (288, 32), "fp32", act="fp32")
    by_hand = Work({"bf16": 2 * 3 * 288 * 32}, (3 * 32 + 32 * 288 + 3 * 288) * 4)
    assert _price([gate], view((3, 3, False)), spec)["roofline.gemm"] == pytest.approx(
        _module(by_hand, spec)
    )


#: The k-pool indexer over a decode context-parallel group of 2: two heads of
#: 8, one pooled key a 4 tokens, a top k of 8 (2 pools), at fp8.
DCP_INDEXER = Module("indexer", "kpool_index", (2, 8, 4, 8), "fp8", 2)


@BOUND
def test_the_k_pool_indexer_over_a_dcp_group_by_hand(spec):
    # Two decode rows at 9: each rank scores its half of their 4 pooled keys
    # and reads them, each row's whole fp8 query read; each of the 2 tokens
    # reads its bf16 key and pooling gate. The group all-gathers each row's
    # local top 2 candidates, an fp32 score and an int32 id each.
    decode = view((1, 9, True), (1, 9, True))
    by_hand = Work({"fp8": 2 * 2 * 8 * 4 / 2}, 2 * 32 + 2 * 16 + 4 / 2 * 8)
    by_hand += allgather(2, 2 * 2 * 2 * 8)
    assert _price([DCP_INDEXER], decode, spec)["roofline.kpool_index"] == pytest.approx(
        _module(by_hand, spec)
    )
    # A prefill past the top k: its one completed pool written by its owner
    # alone; each rank scores its half of the 9 queries' 9 scores against
    # both pooled keys, read once after each rank's shard is read and copied
    # out of the cache and the 2 all-gathered; the group all-gathers the
    # selections, an int32 a selected pool.
    prefill = view((6, 10, False), (3, 3, False))
    by_hand = Work({"fp8": 2 * 2 * 8 * 9 / 2}, 9 * 32 + 1 / 2 * 8)
    by_hand += Work({}, 9 / 2 * 16 + 2 * 8)
    by_hand += Work({}, 2 * 2 / 2 * 8) + allgather(2, 2 * 8)
    by_hand += allgather(2, 9 * 2 * 4)
    assert _price([DCP_INDEXER], prefill, spec)[
        "roofline.kpool_index"
    ] == pytest.approx(_module(by_hand, spec))
