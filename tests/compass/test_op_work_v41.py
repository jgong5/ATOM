# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's op kinds, priced from each leaf's own arguments and what it
states.

Each extractor matches a hand count on one shape; the sparse attention, bf16
and both FP8 kinds, and the indexer's scorer read their entries at the
geometry their leaf states, over the queries the leaf holds, and are refused
by name where it states none; every leaf of the V4.1-Flash TP4 captures, EP
off and EP4, gfx950's EP4 decode, and an FP8-KV decode at gfx950 (mono off)
and gfx1250 prices; and the op-level backend prices a V4.1-Flash decode step
and a prefill step on MI455 A0's spec, and an FP8-KV decode step on its
arch's, a decode step over a longer context higher. Every leaf of an FP8-KV
prefill prices, its KV plane launches among them.
"""

import json

import pytest
from test_capture_v41_flash import (
    ARGS,
    COMPILED,
    EP4,
    SHAPES,
    TP,
    TREE,
    capture,
    traced,
)
from test_op_work import BF16, F32, I32, leaf, rows, t

from compass.cost.resolver import CostRefused
from compass.cost.spec import MachineSpec
from compass.cost.work import Work, gemm, price
from compass.engines.atom.bench.ops import leaves
from compass.engines.atom.capture.forward import (
    V41_ATTENTION,
    V41_FP8_ATTENTION,
    V41_FUSED_ATTENTION,
    V41_SCORERS,
)
from compass.pricing import BatchView, RequestShape
from compass.pricing.op.op_graph import OpGraphBackend
from compass.pricing.op.op_work import work

FP8, E8M0, I64 = "torch.float8_e4m3fn", "torch.float8_e8m0fnu", "torch.int64"
MACHINES = TREE / "tests/compass/machines"
MI455 = MachineSpec.from_mapping(json.loads((MACHINES / "mi455-a0.json").read_text()))
MI355X = MachineSpec.from_mapping(
    json.loads((MACHINES / "mi355x-node1.json").read_text())
)
#: Window 4, every 2 tokens compressed, the top 3 read.
GEOMETRY = {"window_size": 4, "compress_ratio": 2, "index_topk": 3}


def sparse(q_rows, stated=GEOMETRY):
    """V4.1's sparse attention over `q_rows` queries of 2 heads of width 8."""
    op = leaf(
        V41_ATTENTION,
        [[q_rows, 2, 8]],
        q=t([q_rows, 2, 8]),
        unified_kv=t([4096, 8], role="KV"),
        kv_indices_prefix=t([q_rows * 3], I32),
        kv_indptr_prefix=t([q_rows + 1], I32),
        kv_indices_extend=t([q_rows * 4], I32),
        attn_sink=t([2], F32, role="weight"),
        softmax_scale=0.35,
        out=t([q_rows, 2, 8]),
    )
    return {**op, "stated": stated} if stated else op


def fp8_sparse(name, q_rows, stated=GEOMETRY):
    """An FP8 sparse attention, `name`, over `q_rows` queries of 2 heads of
    width 8, its KV pool, ring, index and sink slots as the capture states
    them: gfx1250's from an FP8 Q with its scales into a bf16 O, gfx950's
    fused one from a bf16 Q with the rotary tables and positions into an FP8
    O with its scales, and at a decode its scratch."""
    kv = {
        "unified_kv": t([4096, 8], FP8, role="KV"),
        "unified_kv_scale": t([4096, 1], E8M0, role="KV"),
        "kv_indices_prefix": t([q_rows * 3], I32),
        "kv_indptr_prefix": t([q_rows + 1], I32),
        "kv": t([256, 8], FP8, role="KV"),
        "kv_scale": t([256, 1], E8M0, role="KV"),
        "kv_indices_extend": t([q_rows * 4], I32),
        "kv_indptr_extend": t([q_rows + 1], I32),
        "attn_sink": t([2], F32, role="weight"),
        "softmax_scale": 0.35,
    }
    if name == V41_FP8_ATTENTION:
        q = {"q": t([q_rows, 2, 8], FP8), "q_scale": t([q_rows, 2, 1], E8M0)}
        o = {"out": t([q_rows, 2, 8])}
    else:
        q = {"q": t([q_rows, 2, 8])}
        q |= {f: t([1048576, 4], role="weight") for f in ("cos", "sin")}
        q |= {"positions": t([q_rows], I64, role="metadata")}
        o = {"out": t([q_rows, 2, 8], FP8), "out_scale": t([q_rows, 2, 1], E8M0)}
        o |= {"workspace": t([q_rows, 2, 4, 10], F32)}
    op = leaf(name, [[q_rows, 2, 8]], **q, **kv, **o)
    return {**op, "stated": stated} if stated else op


def scorer(ratio, candidates, stated=True):
    """V4.1's FP8 scorer of one query over 4 index heads of width 16."""
    op = leaf(
        V41_SCORERS[0],
        q_fp8=t([1, 1, 4, 16], FP8),
        kv_cache=t([1024, 8, 1, 20], "torch.uint8", role="KV"),
        weights=t([1, 4], F32),
        out_logits=t([1, 4096], F32),
        context_lens=t([1], I32),
        kv_indices=t([1, 512], I32),
    )
    held = {"compress_ratio": ratio, "index_candidates": candidates}
    return {**op, "stated": held} if stated else op


def test_the_sparse_attention_reads_the_window_and_the_top_compressed_entries():
    # Row 1 at context 300: its last 4 tokens and the top 3 of its 150
    # compressed entries. Row 2 at context 5: 4 and 2. Two products of width
    # 8 per head and entry, each entry read once in bf16 and its index in 4
    # bytes, Q, sink and O once.
    got = work(sparse(2), rows((1, 300), (1, 5)), TP, "bf16")

    entries = 4 + 3 + 4 + 2
    io = 2 * 2 * 8 * 2 + 2 * 4 + 2 * 2 * 8 * 2
    assert got == Work({"bf16": 4 * 2 * 8 * entries}, entries * (8 * 2 + 4) + io)


@pytest.mark.parametrize("pool, width", [("fp8", 1), ("fp4", 0.5)])
@pytest.mark.parametrize(
    "name, q_bytes, o_bytes",
    [(V41_FP8_ATTENTION, 1, 2), (V41_FUSED_ATTENTION, 2, 1)],
    ids=["gfx1250", "gfx950_fused"],
)
def test_an_fp8_sparse_attention_reads_its_entries_once_at_its_pool_s_width(
    name, q_bytes, o_bytes, pool, width
):
    # The same 13 entries as the bf16 kind's, each and its index read once, and two
    # products of width 8 per head and entry at fp8, gfx950's from a bf16 Q
    # too. A packed fp4 pool holds two values a byte. Q, sink and O once, each in
    # its own dtype; the scale planes, the rotary tables, the positions and the
    # scratch left out.
    op = fp8_sparse(name, 2)
    if pool == "fp4":
        op["args"]["unified_kv"] = t([4096, 4], "torch.uint8", role="KV")
    got = work(op, rows((1, 300), (1, 5)), TP, pool)

    entries = 4 + 3 + 4 + 2
    io = 2 * 2 * 8 * q_bytes + 2 * 4 + 2 * 2 * 8 * o_bytes
    assert got == Work({"fp8": 4 * 2 * 8 * entries}, entries * (8 * width + 4) + io)


def test_a_leaf_of_fewer_queries_than_the_step_runs_each_row_s_last_ones():
    # A replayed prefill's tail: a 512-token prompt whose decoder layer runs
    # its last 4 rows, each over the context before it.
    tail = work(sparse(4), rows((512, 512), decode=False), TP, "bf16")

    assert tail == work(sparse(4), rows((4, 512), decode=False), TP, "bf16")
    assert tail != work(sparse(4), rows((4, 4), decode=False), TP, "bf16")


def test_the_scorer_scores_every_compressed_entry_or_at_most_its_candidates():
    view = rows((1, 300))
    io = 4 * 16 + 4 * 4

    # 150 compressed entries before the query, each one product of width 16
    # per head and read once in fp8.
    assert work(scorer(2, None), view, TP, "bf16") == Work(
        {"fp8": 2 * 4 * 16 * 150}, 150 * 16 + io
    )
    # Its last 100, where an earlier layer chose 100 candidates.
    assert work(scorer(2, 100), view, TP, "bf16") == Work(
        {"fp8": 2 * 4 * 16 * 100}, 100 * 16 + io
    )


@pytest.mark.parametrize(
    "op, missing",
    [
        (sparse(2, stated=None), ", ".join(GEOMETRY)),
        (fp8_sparse(V41_FP8_ATTENTION, 2, stated=None), ", ".join(GEOMETRY)),
        (fp8_sparse(V41_FUSED_ATTENTION, 2, stated=None), ", ".join(GEOMETRY)),
        (scorer(2, None, stated=False), "compress_ratio, index_candidates"),
    ],
    ids=["attention", "fp8_attention", "fused_attention", "scorer"],
)
def test_a_leaf_that_states_no_geometry_is_refused_by_name(op, missing):
    with pytest.raises(CostRefused, match=f"{op['op']}: the leaf states no {missing}"):
        work(op, rows((1, 300), (1, 5)), TP, "bf16")


def test_the_in_place_inverse_rotation_moves_its_rope_lanes_and_its_positions():
    op = leaf(
        "aiter.inverse_rope_inplace.default",
        x=t([16, 16, 512]),
        cos=t([1048576, 1, 1, 32], role="metadata"),
        sin=t([1048576, 1, 1, 32], role="metadata"),
        positions=t([16], I64, role="metadata"),
        rope_dim=64,
    )

    # The last 64 of each head's 512 lanes, read and written back.
    assert work(op, rows(*[(1, 9)] * 16), TP, "bf16") == Work(
        {}, 2 * 16 * 16 * 64 * 2 + 16 * 8
    )


def test_the_delayed_hyper_connection_projects_each_row_s_widened_residual():
    op = leaf(
        "aiter.v41_mhc_pre_delayed.default",
        [[1, 3, 8], [1, 3, 4], [1, 3, 4], [1, 3, 4, 4]],
        residual=t([1, 3, 4, 8]),
        pre_mix=t([1, 3, 4], F32),
        hc_fn=t([24, 32], F32, role="weight"),
        hc_scale=t([3], F32, role="weight"),
        hc_base=t([24], F32, role="weight"),
        norm_weight=t([8], role="weight"),
        rms_eps=1e-6,
    )

    # 3 rows of 4 copies of width 8 onto 24 mixes; every argument read once,
    # the 96 output elements written at a byte each.
    read = 96 * 2 + 12 * 4 + 768 * 4 + 3 * 4 + 24 * 4 + 8 * 2
    assert work(op, rows((3, 3), decode=False), TP, "bf16") == Work(
        {"bf16": 2 * 3 * 4 * 8 * 24}, read + 96
    )


@pytest.mark.parametrize("dequantize, written", [(False, 128 * 33 / 32), (True, 256)])
def test_the_group_32_quant_writes_fp8_and_a_scale_byte_per_32(dequantize, written):
    op = leaf(
        "atom.model_ops.blockscale:quantize_fp8", x=t([2, 64]), dequantize=dequantize
    )

    assert work(op, rows((2, 2)), TP, "bf16") == Work({}, 256 + written)


def test_the_per_group_quant_reads_its_rows_and_writes_fp8_with_a_scale_per_group():
    # 2 rows of 64 bf16 read once and written in fp8, with an e8m0 scale for
    # each group of 32: a DP-attention rank's quant before its MoE dispatch.
    op = leaf(
        "aiter.dynamic_per_group_scaled_quant.default",
        out=t([2, 64], FP8),
        input=t([2, 64]),
        scales=t([2, 2], E8M0),
        group_size=32,
        shuffle_scale=False,
    )

    assert work(op, rows((2, 2)), TP, "bf16") == Work({}, 256 + 128 + 4)


@pytest.mark.parametrize("stated, each", [(E8M0, 1), (None, 4)], ids=["e8m0", "fp32"])
def test_the_routed_group_quant_writes_a_scale_a_group_in_its_scale_type(stated, each):
    # 2 rows of 64 bf16 read once and written in fp8, with a scale for each
    # group of 32 in the type the leaf states, its schema's fp32 where the
    # leaf leaves it out.
    scale_type = {"scale_type": stated} if stated else {}
    op = leaf(
        "aiter_routed.per_group_quant.default",
        [[2, 64], [2, 2]],
        x=t([2, 64]),
        scale=None,
        quant_dtype=FP8,
        group_size=32,
        **scale_type,
    )

    assert work(op, rows((2, 2)), TP, "bf16") == Work({}, 256 + 128 + 4 * each)


def test_the_dual_norm_quant_writes_both_sides_in_mxfp8():
    op = leaf(
        "aiter.ops.triton.quant.fused_mxfp8_quant:fused_dual_rmsnorm_mxfp8_quant",
        q=t([2, 64]),
        k=t([2, 32]),
        q_weight=t([64], role="weight"),
        k_weight=t([32], role="weight"),
        yq=None,
    )

    read = 256 + 128 + 128 + 64
    assert work(op, rows((2, 2)), TP, "bf16") == Work({}, read + 192 * 33 / 32)


def test_the_norm_rope_window_writes_both_sides_in_mxfp8_as_the_dual_norm_does():
    # gfx950's launch beside its fused attention: 2 tokens' Q (64 wide) and KV
    # rows (32 wide) read once in bf16 with both norm weights and the
    # positions, each side written as FP8 values and an E8M0 scale per 32, the
    # KV row to a decode's ring.
    op = leaf(
        "atom.model_ops.deepseek_v41.rope_window:_launch_norm_rope_window",
        q=t([2, 64]),
        kv=t([2, 32]),
        q_weight=t([64], role="weight"),
        kv_weight=t([32], role="weight"),
        q_values=t([2, 64], FP8),
        q_scales=t([2, 2], E8M0),
        positions=t([2], I64, role="metadata"),
        values=None,
        scales=None,
        pool=[
            t([256, 32], "torch.uint8", role="kv"),
            t([256, 1], "torch.uint8", role="kv"),
        ],
    )

    read = 256 + 128 + 128 + 64 + 16
    got = work(op, rows((1, 5), (1, 9)), TP, "bf16")
    assert got == Work({}, read + 192 * 33 / 32)


def test_a_block_scaled_fp8_gemm_reads_its_scales_once():
    op = leaf(
        "aiter.gemm_a8w8_blockscale.default",
        [[16, 32]],
        XQ=t([16, 64], FP8),
        WQ=t([32, 64], FP8, role="weight"),
        x_scale=t([16, 2], E8M0),
        w_scale=t([1, 2], E8M0, role="weight"),
        dtype=BF16,
    )

    want = gemm(16, 32, 64, "fp8", "fp8", "bf16") + Work({}, 32 + 2)
    assert work(op, rows(*[(1, 9)] * 16), TP, "bf16") == want


@pytest.mark.parametrize("width, fill", [(1, None), (3, t([1, 64]))])
def test_the_stream_state_writes_each_row_s_streams_and_pre_mix_from_its_anchor(
    width, fill
):
    op = leaf(
        "atom.model_ops.deepseek_v41.mhc:write_stream_state",
        residual=t([6, 4, 64]),
        pre_mix=t([6, 4], F32),
        anchors=t([6 // width, 64]),
        block_h=64,
        width=width,
        fill=fill,
    )

    # 6 rows of 4 streams written, and their fp32 pre-mix; the anchors and a
    # DSpark block's fill read.
    read = (6 // width) * 64 * 2 + (64 * 2 if fill else 0)
    assert work(op, rows((1, 9)), TP, "bf16") == Work(
        {}, 6 * 4 * 64 * 2 + 6 * 4 * 4 + read
    )


def test_the_mxfp8_batched_gemm_prices_each_group_at_either_lift():
    out, x = t([16, 2, 1024], FP8), t([16, 2, 4096], FP8)
    w = t([2, 1024, 4096], FP8, role="weight")
    x_scale, w_scale = t([16, 2, 128], E8M0), t([2, 32, 128], E8M0, role="weight")
    runner = leaf(
        "aiter.ops.flydsl.batched_gemm_a8w8_gfx1250:run_bmm_a8w8_mxfp8_32_gfx1250",
        XQ=x,
        WQ=w,
        x_scale=x_scale,
        w_scale=w_scale,
        Out=out,
    )
    launch = leaf(
        "aiter.ops.flydsl.batched_gemm_a8w8_gfx950:_launch",
        tensors=[out, x, w, x_scale, w_scale, t([4], F32), t([4], I32)],
        m=16,
    )

    one = gemm(16, 1024, 4096, "fp8", "fp8", "fp8")
    want = one + one + Work({}, 16 * 2 * 128 + 2 * 32 * 128)
    assert work(runner, rows((1, 9)), TP, "bf16") == want
    assert work(launch, rows((1, 9)), TP, "bf16") == want


def test_a_routed_operator_prices_as_the_kind_it_routes():
    args = {
        "XQ": t([16, 5120], FP8),
        "WQ": t([1792, 5120], FP8, role="weight"),
        "x_scale": t([16, 160], E8M0),
        "w_scale": t([56, 160], E8M0, role="weight"),
        "dtype": BF16,
    }
    routed = leaf("aiter_routed.gemm_a8w8_blockscale.default", [[16, 1792]], **args)
    native = leaf("aiter.gemm_a8w8_blockscale.default", [[16, 1792]], **args)

    view = rows((1, 9))
    assert work(routed, view, TP, "bf16") == work(native, view, TP, "bf16")


def test_a_row_gather_moves_each_row_of_each_tensor_in_and_out():
    op = leaf(
        "atom.model_ops.attentions.token_layout.gather:gather_rows",
        rows=t([3], I32),
        dim=1,
        out=None,
        tensors=[t([1, 10, 4]), t([1, 10, 2], F32)],
    )

    assert work(op, rows((10, 10), decode=False), TP, "bf16") == Work(
        {}, 2 * 3 * (4 * 2 + 2 * 4) + 3 * 4
    )


def test_an_index_fill_writes_the_slices_its_index_names():
    # Two of ten 6-wide fp32 rows reset, not the whole tensor.
    op = leaf(
        "aten.index_fill_.int_Scalar",
        [[10, 6]],
        self=t([10, 6], F32, role="KV"),
        dim=0,
        index=t([2], I64),
        value=0,
    )

    assert work(op, rows((1, 9)), TP, "bf16") == Work({}, 2 * 6 * 4 + 2 * 8)


def _view(shape: str, context=1024) -> BatchView:
    """The capture's rows, a decode row over `context` tokens; a prefill's
    final chunk samples."""
    sizes = dict(part.split("=") for part in shape.split()[1:])
    if shape.startswith("decode"):
        held = (RequestShape(1, context, True),) * int(sizes["B"])
        return BatchView(held, produces_output=True)
    tokens = int(sizes["T"])
    return BatchView((RequestShape(tokens, tokens, False),), produces_output=True)


CAPTURES = [
    (SHAPES + ARGS, "gfx1250", 1),
    (SHAPES + ARGS + EP4, "gfx1250", TP),
    ("--width 16" + ARGS + EP4, "gfx950", TP),
]


@pytest.mark.parametrize(
    "argv, arch, ep", CAPTURES, ids=["gfx1250_ep_off", "gfx1250_ep4", "gfx950_ep4"]
)
def test_every_v41_flash_leaf_prices(argv, arch, ep, tmp_path_factory):
    graphs = capture(tmp_path_factory, argv, arch)
    kinds = set()
    for shape, (graph, _) in graphs.items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = work(op, view, TP, "bf16", ep)
            assert w is None or price(w, MI455) > 0

    assert V41_ATTENTION in kinds
    assert COMPILED in kinds if arch == "gfx950" else V41_SCORERS[0] in kinds

    # The op-level backend prices each step, a decode over a longer context
    # higher: its scorers read more entries.
    for shape, (graph, _) in graphs.items():
        backend = OpGraphBackend(
            MI455, lambda *s, g=graph: g["region"], tp=TP, kv="bf16", ep=ep
        )
        assert backend.price(_view(shape)).seconds > 0
    graph, _ = graphs["decode B=16"]
    backend = OpGraphBackend(MI455, lambda *s: graph["region"], tp=TP, kv="bf16", ep=ep)
    near, far = (backend.price(_view("decode B=16", c)).seconds for c in (1024, 65536))
    assert far > near


#: The FP8-KV captures, by arch: its prelude, its FP8 attention and its spec.
#: gfx950's decode runs V4.1's mono decode unless it is switched off, whose
#: trace refuses by design.
FP8_KV = {
    "gfx950": (
        "import os; os.environ['ATOM_MONO_ENABLE'] = '0'\n",
        V41_FUSED_ATTENTION,
        MI355X,
    ),
    "gfx1250": ("", V41_FP8_ATTENTION, MI455),
}
FP8_ARGS = SHAPES + " -- --kv_cache_dtype fp8 --index-cache-dtype fp8"
#: The prefill's launches on the FP8 cache's raw KV planes.
PLANE_LAUNCHES = {
    "atom.model_ops.attentions.deepseek_v41.planes:" + name
    for name in ("reset_windows", "_launch_stage_window", "_launch_write_planes")
}


@pytest.fixture(scope="module")
def fp8_graphs(tmp_path_factory):
    """Each arch's FP8-KV decode and prefill, traced at once: by arch, each
    shape's graph."""
    keys = [(FP8_ARGS, arch, prelude) for arch, (prelude, *_) in FP8_KV.items()]
    traced(tmp_path_factory, *keys)
    return {key[1]: capture(tmp_path_factory, *key) for key in keys}


@pytest.mark.parametrize("arch", FP8_KV)
def test_every_leaf_of_an_fp8_kv_decode_prices(arch, fp8_graphs):
    _, attention, machine = FP8_KV[arch]
    graph, _ = fp8_graphs[arch]["decode B=16"]
    view = _view("decode B=16")
    kinds = set()
    for op, _ in leaves(graph["region"]).values():
        kinds.add(op["op"])
        w = work(op, view, TP, "fp8")
        assert w is None or price(w, machine) > 0

    assert attention in kinds
    # The op-level backend prices the step, higher over a longer context.
    backend = OpGraphBackend(machine, lambda *s: graph["region"], tp=TP, kv="fp8")
    near, far = (backend.price(_view("decode B=16", c)).seconds for c in (1024, 65536))
    assert far > near > 0


@pytest.mark.parametrize("arch", FP8_KV)
def test_every_leaf_of_an_fp8_kv_prefill_prices(arch, fp8_graphs):
    _, attention, machine = FP8_KV[arch]
    kinds = set()
    for shape, (graph, _) in fp8_graphs[arch].items():
        if shape.startswith("decode"):
            continue
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = work(op, view, TP, "fp8")
            assert w is None or price(w, machine) > 0

    assert attention in kinds
    assert PLANE_LAUNCHES <= kinds
