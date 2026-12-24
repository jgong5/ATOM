# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1-Flash's FP8 window plane launches, its DSpark window read and
its 4-wave MXFP8 GEMM, priced from each leaf's own arguments.

Each extractor matches a hand count on one leaf: a plane launch over the ring
rows it touches, not its pools' spans; the GEMM built from its ints, fp8
whatever dtype its operands carry. Each prices a leaf's signature, the form a
measured point records, alike. Every leaf of Cell A v2's graphs at gfx950
prices, decode and prefill, target, drafter and draft-KV pass, and the
op-level backend a run builds prices its DP4 decode and prefill steps.
"""

import json
import re

import pytest
from test_capture_v41_flash import TP, traced
from test_capture_v41_long_prefill import CELL_A, LAUNCH, PARTS, SHUFFLE
from test_op_graph import _engine
from test_op_work import I32, ONE, leaf, rows, t
from test_op_work_v41 import E8M0, FP8, I64, MI355X

from compass.cost.artifacts import ArtifactStore, Kind, Topology
from compass.cost.work import Work, price
from compass.engines.atom import run as compass_run
from compass.engines.atom.bench.ops import leaves, signature
from compass.engines.atom.capture import forward
from compass.engines.atom.run.mono_plan import RESOLVED_ARCH
from compass.pricing import BatchView, RequestShape
from compass.pricing.op.op_work import work

PLANES = "atom.model_ops.attentions.deepseek_v41.planes:"
U8 = "torch.uint8"
#: A ring of 4 rows of 64 values: a row 64 FP8 codes and 2 e8m0 scales.
RING, DIM, ROW = 4, 64, 66
POOL = t([1000], U8, role="kv")
WINDOW = "atom.model_ops.attentions.pool_layout.v4_pool_geometry:WindowParams"


def priced(op, view=ONE) -> Work:
    """`op`'s work, which its signature, the leaf a measured point records,
    prices alike: each KV argument there sized None along its pool."""
    got = work(op, view, 1, "fp8")
    assert work(json.loads(signature(op)), view, 1, "fp8") == got
    return got


def test_a_window_reset_zeroes_each_fresh_request_s_ring_in_every_layer():
    op = leaf(
        PLANES + "reset_windows",
        sources=[POOL] * 3,
        ptrs=t([3, 2], I64, role="kv"),
        slots=t([2], I64, role="kv"),
        ring=RING,
        dim=DIM,
    )
    # The 2 requests starting at their first token: 3 layers' rings at their
    # slots zeroed, the slots and the 3 layers' 2 plane pointers read. The
    # one past a cached prefix keeps its ring.
    view = rows((3, 3), (2, 6), (4, 4), decode=False)
    zeroed = 3 * 2 * RING * ROW
    assert priced(op, view) == Work({}, zeroed + 2 * 8 + 6 * 8)
    # a decode starts no request over
    assert priced(op) == Work({}, 6 * 8)


def test_a_window_staging_copies_each_live_request_s_ring():
    op = leaf(
        PLANES + "_launch_stage_window",
        data=t([40, DIM], U8, role="kv"),
        scale=t([40, 2], U8, role="kv"),
        output=t([20, DIM], U8),
        output_scale=t([20, 2], U8),
        slots=t([4], I32),
        cu_seqlens_q=t([5], I32),
        ring=RING,
        dim=DIM,
    )
    # The step's 2 requests' rings read and written, its 2 padded requests
    # copying nothing, and the slots and offsets read.
    view = rows((3, 3), (2, 6), decode=False)
    assert priced(op, view) == Work({}, 2 * 2 * RING * ROW + 4 * 4 + 5 * 4)


def test_a_window_commit_writes_each_request_s_last_ring_tokens():
    state = [["ring_start", 0], ["slot_rows", RING], ["ring_slots", RING]]
    op = leaf(
        PLANES + "_launch_write_planes",
        values=t([8, DIM], FP8),
        scales=t([8, 2], E8M0),
        data=t([40, DIM], U8, role="kv"),
        scale=t([40, 2], U8, role="kv"),
        positions=t([8], I64),
        batch_ids=t([8], I32),
        cu_seqlens_q=t([3], I32),
        slots=t([2], I32),
        window={"object": WINDOW, "state": state},
        cached_until=None,
        dim=DIM,
    )
    view = rows((6, 6), (2, 9), decode=False)
    ids = 8 * 4 + 3 * 4 + 2 * 4
    # The first request's last 4 tokens and the second's 2: each row read and
    # written, its position read; every token's request id read.
    assert priced(op, view) == Work({}, 6 * (2 * ROW + 8) + ids)
    # A resuming forward's rows past where it resumed are not stated.
    resumed = {**op, "args": {**op["args"], "cached_until": t([2], I32)}}
    assert priced(resumed, view) == Work({}, ids)


def test_a_draft_window_read_widens_each_layer_s_ring_at_each_slot():
    held = {
        "sources": [POOL] * 5,
        "ptrs": t([5, 2], I64, role="kv"),
        "layer_ids": t([5], I64, role="kv"),
        "slots": t([2], I32),
        "ring": RING,
        "dim": DIM,
    }
    # 3 layers' rings at 2 slots, each row read in FP8 and written in bf16
    op = leaf(PLANES + "gather_windows", layers=t([3, 1, 1], I64), **held)
    row = ROW + 2 * DIM
    assert priced(op) == Work({}, 6 * RING * row + 3 * 8 + 2 * 4)
    # one layer, by its index
    one = leaf(PLANES + "gather_windows", layers=2, **held)
    assert priced(one) == Work({}, 2 * RING * row + 2 * 4)


def _4wave(m, groups, n, k, **variant):
    """The 4-wave launch of `XQ [m, groups, k]` through `groups` `[n, k]`
    weights, its operands int8 as aiter hands them."""
    return leaf(
        LAUNCH,
        a=t([m * groups * k], "torch.int8"),
        w=t([groups * n * k], "torch.int8", role="weight"),
        c=t([m * groups * n * 2], U8),
        xs=t([m * groups * k // 32], U8),
        ws=t([groups * n * k // 32], U8, role="weight"),
        m=m,
        n_tot=groups * n,
        k=k,
        device="cuda:0",
        xcd_remap=True,
        store_nt=False,
        **variant,
    )


def test_the_4_wave_gemm_is_built_from_its_ints_in_fp8():
    m, groups, n, k = 256, 8, 128, 512
    variant = {"a_scale_rowmajor": False, "b_scale_32x32": True}
    op = _4wave(
        m, groups, n, k, batch=groups, n_per_batch=n, fuse_quant=True, **variant
    )
    flops = {"fp8": 2 * m * groups * n * k}
    scales = (m * groups * k + groups * n * k) // 32
    # Each group's GEMM in fp8, both block scales read, the output's fp8 codes
    # and their e8m0 scales written.
    out = m * groups * n * (1 + 1 / 32)
    moved = groups * (m * k + n * k) + scales + out
    assert priced(op) == Work(flops, moved)
    # Its variant's defaults: one group, a bf16 output.
    plain = _4wave(m, 1, n, k)
    moved = m * k + n * k + (m * k + n * k) // 32 + m * n * 2
    assert priced(plain) == Work({"fp8": 2 * m * n * k}, moved)


def test_the_4_wave_gemm_s_scale_shuffle_pads_each_group_s_rows_to_32():
    op = leaf(SHUFFLE, scale=t([100, 8, 16], U8), batch=8)
    # read once, and each of the 8 groups' 100 rows padded to 128 and written
    assert priced(op) == Work({}, 100 * 8 * 16 + 8 * 128 * 16)


#: Cell A's decode widths and prefills, a prefill one request of its tokens.
WIDTHS, PREFILLS = (16, 64), (1024, 2048, 8192, 32768)
SHAPES = " ".join(
    [*(f"--width {w}" for w in WIDTHS), *(f"--prefill {n} 1" for n in PREFILLS)]
)
KINDS = {LAUNCH, SHUFFLE} | {
    PLANES + name
    for name in (
        "reset_windows",
        "_launch_stage_window",
        "_launch_write_planes",
        "gather_windows",
    )
}


@pytest.fixture(scope="module")
def cell_a(tmp_path_factory):
    """Cell A's shapes traced at gfx950: the root it ran under, and each
    published graph by its shape and part."""
    [(done, root)] = traced(tmp_path_factory, (f"{SHAPES} -- {CELL_A}", "gfx950", ""))
    assert done.returncode == 0, done.stderr[-4000:]
    store, rank = ArtifactStore(str(root / "store")), Topology().ranks()[0]
    graphs = {}
    for token in re.findall(r"^published .* as (\w+)$", done.stdout, re.MULTILINE):
        entry = store.read(store.key_from_token(Kind.OP_GRAPH, token))
        graph = json.loads(entry.read_member("graph", rank, "json"))
        graphs[graph["shape"], graph["structure"].rsplit(" dp=4 ", 1)[1]] = graph
    return root, graphs


def _view(shape: str, output=True, dp=None) -> BatchView:
    """A step at `shape`: a decode's rows each verifying 5 drafts over 1024
    tokens, a prefill's request its tokens; as rank 0 of a DP group of `dp`
    ranks alike."""
    sizes = dict(part.split("=") for part in shape.split()[1:])
    if shape.startswith("decode"):
        held = (RequestShape(6, 1024, True),) * int(sizes["B"])
    else:
        held = (RequestShape(int(sizes["T"]), int(sizes["T"]), False),)
    if dp is None:
        return BatchView(held, produces_output=output)
    gathered = dp * sum(r.query_tokens for r in held)
    return BatchView(
        held,
        moe_routed_rows=gathered,
        moe_tokens=gathered,
        dp_rank=0,
        produces_output=output,
    )


def test_every_leaf_of_cell_a_s_graphs_prices(cell_a):
    _, graphs = cell_a
    kinds = set()
    for (shape, part), graph in graphs.items():
        view = _view(shape)
        for op, _ in leaves(graph["region"]).values():
            kinds.add(op["op"])
            w = priced(op, view) if op["op"] in KINDS else work(op, view, 1, "fp8")
            assert w is None or price(w, MI355X) > 0, (shape, part, op["op"])

    # target, drafter and draft-KV pass, of a decode and a prefill's two chunks
    decode = {f"decode eager{p}" for p in ("", " draft kv", " draft")}
    assert set(graphs) == {(f"decode B={w}", p) for w in WIDTHS for p in decode} | {
        (f"prefill T={n} B=1", p) for n in PREFILLS for p in PARTS
    }
    assert KINDS <= kinds


def test_a_run_prices_cell_a_s_dp4_decode_and_prefill_steps(cell_a):
    root, graphs = cell_a
    # The acceptance length, which no graph's key names, left out: here ATOM's
    # synthetic acceptance would import aiter's sampler, which asks the driver
    # for its arch.
    args = CELL_A.replace(" --spec-decode-acceptance-length 3.51", "")
    config = forward._config(str(root / "model"), TP, args.split())
    config.quant_config = _engine(graphs["decode B=16", "decode eager"])["quant_config"]
    setattr(config, RESOLVED_ARCH, MI355X.value("device.arch"))
    backend = compass_run.op_graph({"store": str(root / "store")}, config, MI355X)

    steps = [_view(f"decode B={w}", dp=4) for w in WIDTHS]
    for n in PREFILLS:
        steps += [_view(f"prefill T={n} B=1", out, dp=4) for out in (True, False)]
    for step in steps:
        cost = backend.price(step)
        assert cost.target_seconds > 0 and cost.draft_seconds > 0, step
