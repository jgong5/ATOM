# SPDX-License-Identifier: MIT
"""DeepSeek-V4-Pro's op kinds, priced from each leaf's own arguments.

Each extractor matches a hand count on one shape, the MoE's in expectation
under uniform routing; the whole attention as one leaf is refused by name;
every leaf of the nightly DPA-TP8 captures, EP off and EP8, has work that
prices, the attention's own kernels among them, and so does every leaf of a
P/D side's, whose indexer cache is fp8; and the op-level backend prices a
V4-Pro decode step and a prefill step. Under `ATOM_USE_TRITON_MOE`
every leaf prices too, the experts at bf16 at EP off, fp8 at EP8, and fp4
under `ATOM_USE_TRITON_MOE_A4W4`.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import comb

import pytest
from test_capture_ir import _decoder, _ops
from test_capture_v4_pro import (
    BF16_PREFILL,
    DPA_TP8,
    EP8,
    FP8_QUERY,
    PRODUCER,
    SHAPES,
    capture,
    trace,
)
from test_op_work import BF16, I32, ONE, _view, leaf, rows, t
from test_work import machine

from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.cost.resolver import CostRefused
from compass.cost.work import (
    Collective,
    Work,
    activated_experts,
    max_rank_load,
    price,
)
from compass.engines.atom.bench.ops import leaves
from compass.pricing import BatchView, RequestShape
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.op.op_work import work

F32, FP8, FP4 = "torch.float32", "torch.float8_e4m3fn", "torch.float4_e2m1fn_x2"
E8M0, U8 = "torch.float8_e8m0fnu", "torch.uint8"
ATTENTION = "aiter.v4_attention_with_output.default"
MORI = "mori.ops.dispatch_combine:EpDispatchCombineOp."
#: The fp8 KV cache's decode attention, aiter's routed operator from ROCm/aiter
#: PR 9206 on.
DECODE = "aiter_routed.mla_decode_fwd_v4_nm.default"
#: A machine stating an fp4 rate, as gfx950 does: V4-Pro's experts run at it.
SPEC = machine(fp4_flops=10e15)
#: The 8 decode rows of the MoE leaves below, each a token of its own.
EIGHT = rows(*[(1, 1)] * 8)


def moe(rows, local, mask=None, quant_type=3):
    """Routed experts of hidden 64 and intermediate 32, top 2, fp4 weights
    with a one-byte scale per 32 of them."""
    return leaf(
        "aiter.fused_moe_.default",
        [[rows, 64]],
        hidden_states=t([rows, 64]),
        w1=t([local, 64, 32], FP4, role="weight"),
        w2=t([local, 64, 16], FP4, role="weight"),
        w1_scale=t([local * 64, 2], U8, role="weight"),
        w2_scale=t([local * 64, 1], U8, role="weight"),
        topk_weight=t([rows, 2], F32),
        topk_ids=t([rows, 2], I32),
        expert_mask=mask and t([mask], I32, role="weight"),
        quant_type=quant_type,
    )


def experts(rows, routed, groups, mask=0, fmt="fp4"):
    """Gate-up `[routed, 64] x [64, 64]` then down `[routed, 32] x [32, 64]`,
    at `fmt`, fp4 where the op quantizes its bf16 rows to the weights'. M is
    the boundary alone: each activated expert's weights and scales once, the
    bf16 rows in and out, their routes and the mask at the share `routed / 2`
    of the `rows`."""
    flops = 2 * routed * 64 * 64 + 2 * routed * 64 * 32
    io = (rows * (64 * 2 + 2 * 4 + 2 * 4 + 64 * 2) + mask * 4) * routed / (2 * rows)
    return Work({fmt: flops}, io + groups * ((64 * 64 + 32 * 64) * 0.5 + 64 * 3))


def close(got, want):
    assert got.flops_by_format == pytest.approx(want.flops_by_format)
    assert (got.bytes, got.comm) == (pytest.approx(want.bytes), want.comm)


@pytest.mark.parametrize("quant_type, fmt", [(3, "fp4"), (0, "bf16")])
def test_the_routed_experts_run_every_route_on_one_rank(quant_type, fmt):
    hit = activated_experts(16, 2, 8)

    got = work(moe(8, 16, quant_type=quant_type), EIGHT, 1, "bf16")
    close(got, experts(8, 16, hit, fmt=fmt))


@pytest.mark.parametrize(
    "mask", [0, 16, 17, 32], ids=["none", "mask", "mask_and_sentinel", "eight_ranks"]
)
def test_under_expert_parallelism_the_busiest_rank_s_share_runs(mask):
    # Four of sixteen experts here: the run's four ranks, whatever mask the
    # leaf carries, the sentinel slot for non-local routes or eight ranks'.
    load, hit = max_rank_load(8, 2, 16, 4), activated_experts(16, 2, 8) / 4

    close(work(moe(8, 4, mask), EIGHT, 1, "bf16", 4), experts(8, load, hit, mask))


TRITON = "aiter.ops.triton.moe."
GEMM = TRITON + "moe_op_gemm_{0}w4:moe_gemm_{0}w4"
#: The activation each Triton experts GEMM kind takes, as its leaf states it:
#: dtype and packed width of a 64-wide row.
ACTS = {"a16": (BF16, 64), "a8": (FP8, 64), "a4": (U8, 32)}


def triton(kind, rows, local, gemm2=False):
    """One of the Triton experts' GEMMs over the routed experts of `moe`'s
    shapes: the gate-up, which gathers the rows and applies SwiGLU, or the
    down, which scatters its routes back into the rows."""
    dtype, packed = ACTS[kind]
    k, n = (32, 64) if gemm2 else (64, 64)
    slot = "scatter_indx" if gemm2 else "gather_indx"
    state = [["gate_scal", t([rows * 2], F32)], ["n_expts_tot", local]]
    return leaf(
        GEMM.format(kind),
        x=t([rows * 2, packed // 2] if gemm2 else [rows, packed], dtype),
        w=t([local, k // 2, n], U8, role="weight"),
        x_scales=t([rows, 2], U8),
        w_scales=t([local, n, k // 32], U8, role="weight"),
        bias=None,
        routing_data={
            "object": TRITON + "moe_routing.routing:RoutingData",
            "state": state + [["n_expts_act", 2]],
        },
        **{slot: t([rows * 2], I32)},
        gammas=t([rows * 2], F32) if gemm2 else None,
        out_dtype=BF16 if gemm2 else FP8,
        apply_swiglu=not gemm2,
        y_out=None,
    )


@pytest.mark.parametrize("ep", [1, 4], ids=["ep_off", "ep4"])
def test_the_triton_experts_gemms_are_the_routed_experts_products(ep):
    # Sixteen experts in all: every one local at EP off, four a rank at EP4.
    local = 16 // ep
    load = 8 * 2 if ep == 1 else max_rank_load(8, 2, 16, ep)
    hit = activated_experts(16, 2, 8) / ep
    share = load / 16

    up, down = (work(triton("a8", 8, local, g), EIGHT, 1, "bf16", ep) for g in (0, 1))

    weights = (32 * 64 + 64 * 2, 16 * 64 + 64 * 1)
    # Gate-up: the fp8 rows, their scales and gather index, and SwiGLU's half
    # written in fp8; down: the routes' fp8 rows, scales, index and weights,
    # and the tokens' bf16 rows.
    io = (8 * 64 + 8 * 2 + 16 * 4 + 16 * 32, 16 * 32 + 8 * 2 + 16 * 8 + 8 * 64 * 2)
    for got, flops, held, moved in zip((up, down), (64 * 64, 32 * 64), weights, io):
        close(got, Work({"fp8": 2 * load * flops}, held * hit + moved * share))


def test_a_triton_down_gemm_writing_into_y_out_moves_the_same_bytes():
    # ATOM's EP path hands the down GEMM the tokens' leading rows of mori's
    # buffer as `y_out`: read as an argument, not written a second time.
    op = triton("a8", 8, 16, gemm2=True)
    alone = work(op, ONE, 1, "bf16")
    op["args"]["y_out"] = t([8, 64], BF16)

    assert work(op, ONE, 1, "bf16") == alone


@pytest.mark.parametrize("kind, fmt", [("a16", "bf16"), ("a8", "fp8"), ("a4", "fp4")])
def test_the_triton_experts_run_at_the_activation_format_their_kind_names(kind, fmt):
    for gemm2 in (False, True):
        got = work(triton(kind, 8, 16, gemm2), EIGHT, 1, "bf16")

        assert got.flops_by_format == {fmt: 2 * 16 * 64 * (32 if gemm2 else 64)}


def test_a_triton_experts_gemm_with_no_routes_is_refused_by_name():
    op = triton("a8", 8, 16)
    op["args"]["gather_indx"] = None

    with pytest.raises(CostRefused, match="moe_gemm_a8w4: no top k in routing_data"):
        work(op, ONE, 1, "bf16")


def test_an_mx_downcast_writes_its_values_and_a_scale_byte_per_32():
    op = leaf(
        TRITON + "quant_moe:downcast_to_mxfp",
        src_tensor=t([8, 64]),
        out_quant_type=FP8,
        axis=-1,
    )

    assert work(op, ONE, 1, "bf16") == Work({}, 8 * 64 * 2 + 8 * 64 + 8 * 2)


def test_a_block_scaled_fp8_gemm_reads_its_scales_once():
    op = leaf(
        "aiter.gemm_a8w8_blockscale_preshuffle_impl.default",
        [[4, 128]],
        x=t([4, 256], FP8),
        weight=t([128, 256], FP8, role="weight"),
        x_scale=t([4, 2], E8M0),
        w_scale=t([1, 2], E8M0, role="weight"),
        dtype="torch.bfloat16",
        prefix="layers.0.ffn.shared_experts.gate_up_proj",
    )

    moved = 4 * 256 + 128 * 256 + 4 * 128 * 2 + 8 + 2
    assert work(op, ONE, 1, "bf16") == Work({"fp8": 2 * 4 * 128 * 256}, moved)


def test_a_block_quant_writes_its_values_and_scales_in_their_formats():
    op = leaf(
        "aiter.per_1x128_e8m0_quant.default",
        [[4, 256], [4, 2]],
        x=t([4, 256]),
        quant_dtype=FP8,
        transpose_scale=True,
    )

    assert work(op, ONE, 1, "bf16") == Work({}, 4 * 256 * 2 + 4 * 256 + 4 * 2)


def test_a_hyper_connection_mix_projects_the_widened_residual():
    op = leaf(
        "aiter.mhc_pre.default",
        [[2, 4, 1], [2, 4, 4], [2, 64]],
        residual=t([2, 4, 64]),
        fn=t([24, 256], I32, role="weight"),
        hc_scale=t([3], F32, role="weight"),
        hc_base=t([24], F32, role="weight"),
        norm_weight=t([64], role="weight"),
    )

    read = 2 * 4 * 64 * 2 + 24 * 256 * 4 + 3 * 4 + 24 * 4 + 64 * 2
    written = (2 * 4 + 2 * 4 * 4 + 2 * 64) * 2
    assert work(op, ONE, 1, "bf16") == Work({"bf16": 2 * 2 * 24 * 256}, read + written)


@pytest.mark.parametrize(
    "name, rows_in, rows_out, sizes, sent",
    [
        # Gathers send 7/8 of the gathered rows; reduce-scatters 7/8 of theirs.
        ("all_gather_with_padding", 2, 16, None, 16),
        ("all_gatherv", 2, 16, [2] * 8, 16),
        # Uneven: the group is the eight `sizes`, not the rows' ratio.
        ("all_gatherv", 3, 10, [3] + [1] * 7, 10),
        ("reduce_scatter_with_unpadding", 16, 2, None, 16),
        ("reduce_scatterv", 16, 2, [2] * 8, 16),
    ],
)
def test_a_dp_exchange_spans_the_group_its_shapes_state(
    name, rows_in, rows_out, sizes, sent
):
    args = {"x": t([rows_in, 64])} | ({"sizes": sizes} if sizes else {})
    op = leaf(f"atom.model_ops.moe:{name}", [[rows_out, 64]], **args)

    assert work(op, ONE, 1, "bf16") == Work(
        {}, (rows_in + rows_out) * 64 * 2, (Collective(8, 7 / 8 * sent * 64 * 2),)
    )


def test_mori_sends_each_token_to_the_ranks_holding_its_experts():
    weights, indices = t([2, 2], F32), t([2, 2], I32)
    dispatch = leaf(
        MORI + "dispatch",
        [[16, 64], [16, 2], [16, 2], [1]],
        input=t([2, 64]),
        weights=weights,
        scales=None,
        indices=indices,
        num_ep_ranks=4,
    )
    combine = leaf(
        MORI + "combine", [[4096, 64]], input=t([16, 64]), weights=None, indices=indices
    )
    # The run's eight ranks, whatever the leaf states, top 2: another rank holds one of a token's experts with
    # chance at least 1 - (7/8)^2, which sixteen experts over eight ranks meet.
    reach = 1 - (7 / 8) ** 2
    assert reach <= 1 - comb(14, 2) / comb(16, 2)

    for op, row in ((dispatch, 64 * 2 + 2 * 4 + 2 * 4), (combine, 64 * 2)):
        sent = 2 * 7 * reach * row
        [c] = work(op, ONE, 1, "bf16", 8).comm
        assert (c.ranks, c.bytes) == (8, pytest.approx(sent))


def test_an_all_to_all_sends_all_but_its_own_split():
    def op(sizes):
        return leaf(
            "_c10d_functional.all_to_all_single.default",
            [[64]],
            input=t([64]),
            output_split_sizes=sizes,
            input_split_sizes=sizes,
            group_name="7",
        )

    assert work(op([8] * 8), ONE, 1, "bf16").comm == (Collective(8, 7 / 8 * 128),)
    assert work(op([22] + [6] * 7), ONE, 1, "bf16").comm == (
        Collective(8, 42 / 64 * 128),
    )
    with pytest.raises(CostRefused, match="no input_split_sizes"):
        work(op([]), ONE, 1, "bf16")


def test_a_hashed_route_does_not_count_its_whole_table():
    op = leaf(
        "atom.model_ops.triton_hash_topk:hash_topk_triton",
        ids=t([8], I32),
        gating_output=t([8, 16]),
        tid2eid=t([129280, 2], I32, role="weight"),
        out_ids=t([8, 2], I32),
        out_weights=t([8, 2], F32),
    )

    assert work(op, ONE, 1, "bf16") == Work({}, 8 * 4 + 8 * 16 * 2 + 8 * 2 * 8)


def test_an_index_build_is_one_launch():
    op = leaf(
        "atom.model_ops.v4_kernels.paged_decode_indices:build_v4_paged_decode_indptr",
        batch_id_per_q_token=t([1], I32, role="metadata"),
        swa_indptr=t([2], I32, role="metadata"),
        T_pad=1,
    )

    assert work(op, ONE, 1, "bf16") == Work()


def test_the_attention_is_refused_by_name():
    op = leaf(
        ATTENTION,
        [[1, 64]],
        x=t([1, 64]),
        positions=t([1], "torch.int64"),
        layer_name={"context": "layers.0.attn"},
    )

    with pytest.raises(CostRefused, match=f"{ATTENTION}: the leaf states the layer"):
        work(op, ONE, 1, "fp8")


def triton_env(a4w4):
    """The environment that runs V4-Pro's experts on the Triton kernels, at
    fp4 activations when `a4w4` is "1"."""
    return {"ATOM_USE_TRITON_MOE": "1", "ATOM_USE_TRITON_MOE_A4W4": a4w4}


TRITON_SHAPES = "--width 1 --prefill 512 1"
#: Each capture the cases read, by name: its trace's arguments and the
#: environment the trace runs under.
CAPTURES = {
    "ep_off": (SHAPES + DPA_TP8, None),
    "ep8": (SHAPES + DPA_TP8 + EP8, None),
    "producer": ("--width 2 --prefill 512 2" + DPA_TP8 + PRODUCER, None),
    "triton ep_off": (TRITON_SHAPES + DPA_TP8, triton_env("0")),
    "triton ep8": (TRITON_SHAPES + DPA_TP8 + EP8, triton_env("0")),
    "triton ep8_a4w4": (TRITON_SHAPES + DPA_TP8 + EP8, triton_env("1")),
    "bf16": ("--prefill 512 1 -- --kv_cache_dtype bf16 --enable-dp-attention", None),
}
#: DeepSeek-V4-Pro at TP8 under MTP2, a 64-token prefill.
MTP2 = "--prefill 64 1 -- --kv_cache_dtype fp8 --method mtp --num-speculative-tokens 2"


@pytest.fixture(scope="module")
def captures(tmp_path_factory):
    """Every capture of `CAPTURES` and the MTP2 trace, all started at once,
    each its own process: by name, the future of its graphs, and under
    "mtp2" the future of the MTP2 trace's root and finished process."""
    mtp2 = tmp_path_factory.mktemp("mtp2")
    with ThreadPoolExecutor(len(CAPTURES) + 1) as pool:
        futures = {
            name: pool.submit(capture, tmp_path_factory, argv, env)
            for name, (argv, env) in CAPTURES.items()
        }
        futures["mtp2"] = pool.submit(lambda: (mtp2, trace(mtp2, MTP2)))
        yield futures


@pytest.mark.parametrize("ep", ["", EP8], ids=["ep_off", "ep8"])
def test_every_v4_pro_leaf_prices(ep, captures):
    graphs = captures["ep8" if ep else "ep_off"].result()
    kinds = set()
    for shape, (graph, _) in graphs.items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = work(op, view, 1, "fp8")
            assert w is None or price(w, SPEC) > 0

    assert ATTENTION not in kinds
    assert {"aiter.fused_moe_.default", "aiter.mhc_pre.default"} <= kinds
    assert {"aiter.pa_sparse_prefill_fp8_opus.default", DECODE} <= kinds
    exchanges = {MORI + "dispatch", MORI + "combine"}
    assert exchanges <= kinds if ep else not exchanges & kinds

    # The op-level backend prices a V4-Pro decode step and a prefill step.
    for shape, view in (
        ("decode B=2", rows((1, 1024), (1, 1024))),
        (
            "prefill T=512 B=1",
            replace(rows((512, 512), decode=False), produces_output=True),
        ),
    ):
        graph, _ = graphs[shape]
        backend = OpGraphBackend(SPEC, lambda *s, g=graph: g["region"], kv="fp8")
        assert backend.price(view).seconds > 0


@pytest.mark.parametrize(
    "name, kind, kv, size, rotary",
    [
        ("bf16", BF16_PREFILL, "bf16", 2, 0),
        ("ep_off", "aiter.pa_sparse_prefill_fp8_opus.default", "fp8", 1, 64 * 2),
    ],
    ids=["bf16", "fp8"],
)
def test_a_prefill_s_later_chunk_reads_its_cached_keys_too(
    name, kind, kv, size, rotary, captures
):
    # 512 new tokens that end at 8192, over 128 heads of width 512. Each reads
    # its window of 128 and the compressed entries before it: at ratio 4 1920 or
    # more, past the top 1024; at 128, 60 from 7681 to 7807, 61, 62 and 63 over
    # the next 128 each, and 64 at 8192. The lists of this graph, traced with
    # nothing cached, name a fraction of them. The row reads
    # its window from the first new token's on, and an int32 index a key.
    graph, _ = captures[name].result()["prefill T=512 B=1"]
    view = replace(rows((512, 8192), decode=False), produces_output=True)
    window = 512 * 128
    keys = {4: window + 512 * 1024}
    keys[128] = window + 127 * 60 + 128 * (61 + 62 + 63) + 64
    read = {4: 512 + 127 + 1024, 128: 512 + 127 + 64}

    seen = set()
    for op in (op for layer in _decoder(graph) for op in layer):
        if op["op"] != kind:
            continue
        ratio = op["stated"]["compress_ratio"]
        seen.add(ratio)
        # Q read, and the 64 bf16 rotary values a head has beside an fp8 one, O
        # written in bf16, the sink, and the row's entries once.
        moved = 512 * 128 * (512 * size + rotary + 512 * 2)
        moved += 128 * 4 + read[ratio] * 512 * size + 4 * keys[ratio]
        want = Work({kv: 2 * 2 * 128 * 512 * keys[ratio]}, moved)
        assert work(op, view, 1, kv) == want
    assert seen == {4, 128}

    backend = OpGraphBackend(SPEC, lambda *s: graph["region"], kv=kv)
    assert backend.price(view).seconds > 0


def test_v4_pro_s_moe_leaves_take_the_run_s_ep_width(captures):
    graph, _ = captures["ep8"].result()["prefill T=512 B=1"]
    view = _view("prefill T=512 B=1")
    found = {op["op"]: op for op, _ in leaves(graph["region"]).values()}
    kinds = ("aiter.fused_moe_.default", MORI + "dispatch", MORI + "combine")
    moe, dispatch, combine = map(found.get, kinds)

    # The run's eight ranks are the width the leaves record: a rank runs its
    # share of every rank's experts, and MORI exchanges among the eight. At
    # one rank every route runs here and nothing is exchanged.
    assert moe["args"]["expert_mask"]["shape"][0] // moe["args"]["w1"]["shape"][0] == 8
    eight, one = (work(moe, view, 1, "fp8", n) for n in (8, 1))
    assert sum(eight.flops_by_format.values()) < sum(one.flops_by_format.values())
    for op in (dispatch, combine):
        assert op["args"]["num_ep_ranks"] == 8
        assert [c.ranks for c in work(op, view, 1, "fp8", 8).comm] == [8]
        assert work(op, view, 1, "fp8", 1).comm == ()


def test_every_leaf_of_a_v4_pro_p_d_side_prices_its_fp8_index_query(captures):
    # P/D pins the indexer cache to fp8, whose query quant is a kind of its own.
    graphs = captures["producer"].result()
    kinds = set()
    for shape, (graph, _) in graphs.items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = work(op, view, 1, "fp8")
            assert w is None or price(w, SPEC) > 0, op["op"]

        # Each capture's graph is its step's that samples.
        backend = OpGraphBackend(SPEC, lambda *s, g=graph: g["region"], kv="fp8")
        assert backend.price(replace(view, produces_output=True)).seconds > 0

    assert FP8_QUERY in kinds


@pytest.mark.parametrize(
    "ep, name, fmt",
    [
        ("", "triton ep_off", "bf16"),
        (EP8, "triton ep8", "fp8"),
        (EP8, "triton ep8_a4w4", "fp4"),
    ],
    ids=["ep_off", "ep8", "ep8_a4w4"],
)
def test_v4_pro_s_triton_experts_price_at_the_format_their_kernels_run(
    ep, name, fmt, captures
):
    graphs = captures[name].result()
    width = 8 if ep else 1

    formats = set()
    for shape, (graph, _) in graphs.items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            w = work(op, view, 1, "fp8", width)
            assert w is None or price(w, SPEC) > 0
            gemm = op["op"].startswith(TRITON + "moe_op_gemm_")
            formats |= set(w.flops_by_format) if gemm else set()
    assert formats == {fmt}

    # The backend hands its EP width to the experts: a rank runs its share of
    # every rank's experts, not every route over its own.
    graph, _ = graphs["prefill T=512 B=1"]
    view = replace(_view("prefill T=512 B=1"), produces_output=True)
    seconds = [
        OpGraphBackend(SPEC, lambda *s: graph["region"], kv="fp8", ep=n).price(view)
        for n in (width, 1)
    ]
    assert seconds[0].seconds < seconds[1].seconds if ep else seconds[0].seconds > 0


def test_a_v4_pro_mtp2_drafter_prices_its_pick_and_its_later_passes(captures):
    # The drafter of `MTP2`'s prefill picks each pass's token from the
    # vocabulary shards, and attends its later passes through the decode
    # operator, which holds its kernels since ROCm/aiter PR 9206.
    root, done = captures["mtp2"].result()
    store = ArtifactStore(str(root / "store"))
    rank = next(iter(Topology().ranks()))
    graphs = {}
    for token in re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE):
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        structure = graph["structure"]
        graphs[structure.endswith(" draft"), " no output" not in structure] = graph
    drafter = graphs.get((True, True))
    assert drafter, done.stderr[-4000:]
    pick = "aiter.lm_head_argmax_pack.default"
    later = [op for op in _ops(drafter["region"]) if op["op"] == DECODE]
    assert later and all("stated" in op for op in later)
    assert pick in {op["op"] for op in _ops(drafter["region"])}

    backend = OpGraphBackend(
        SPEC,
        lambda *shape, draft=False: graphs.get((draft, shape[3]), {}).get("region"),
        tp=8,
        kv="fp8",
        drafts=2,
    )
    view = BatchView((RequestShape(64, 64, False),), produces_output=True)
    assert backend.price(view).draft_seconds > 0
