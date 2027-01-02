# SPDX-License-Identifier: MIT
"""`compass measure ops`, the parts that run with no device.

Graphs are built by `trace ops`'s own folding (`capture.graph.build`); the
stub runs beside a stand-in runner whose input preparation sets ATOM's forward
context, as ATOM's runner does, and whose forward raises.
"""

import collections
import contextlib
import dataclasses
import functools
import gc
import inspect
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from on_arch_apart import handed_on
from test_artifact_store import clean_checkout  # noqa: F401  autouse
from test_bench_replay import _line, rule  # noqa: F401  the rule fixture
from test_filler_tokens import model_dir  # noqa: F401  the model_dir fixture

from atom.config import Config
from atom.utils import block_convert
from atom.utils import forward_context as fctx
from compass.cost.artifacts import ArtifactStore, Kind, keyed_platform, machine_platform
from compass.cost.spec import MachineSpec
from compass.engines.atom.bench import measure, ops
from compass.engines.atom.capture import driverless
from compass.engines.atom.capture.forward import decode, prefill
from compass.pricing.op import ir
from compass.pricing.op.capture.graph import Traced, build, to_json
from compass.pricing.op.ir.nodes import Reduced
from compass.tools import cli

pytestmark = pytest.mark.usefixtures("unpriced")


@pytest.fixture(autouse=True)
def seeded():
    """torch's generator seeded for each test, and restored after. The stub
    draws its planes and activations from it (`ops._random`), and torch's CPU
    `randn` returns an exact zero wherever its Box-Muller transform draws a
    uniform 0, about once in 11 million values. A test reading zeros as not
    drawn takes one for a missed draw; unseeded, whether one lands in its rows
    hangs on what ran before it in the process."""
    with torch.random.fork_rng(devices=()):
        torch.manual_seed(0)
        yield


F32 = "torch.float32"
KEY = "model.layers.{L}.attn"
TREE = pathlib.Path(__file__).resolve().parents[2]


def _t(shape, role, stride=None, dtype=F32):
    stride = stride or [s for s in torch.empty(shape).stride()]
    return ir.Tensor(tuple(shape), dtype, tuple(stride), role)


def _leaf(name, *args, key=None):
    ref = key and ir.ContextRef(key)
    return ir.Op(name, "opaque_leaf", args, (), context_ref=ref)


def _graph(*layer_ops, layers=4):
    """`layer_ops` in each of `layers` layers, as JSON."""
    items = [(i, op) for i in range(layers) for op in layer_ops]
    return json.loads(to_json(build(items, Traced("x tp=1 decode eager", "B=2"))))


class _Stream(str):
    """A stand-in stream, by name: nothing runs on it, so it waits for nothing."""

    def wait_stream(self, other):
        pass


class _Capture(contextlib.nullcontext):
    """`torch.cuda.graph` capturing nothing, on a stand-in stream."""

    capture_stream = _Stream("capture")

    def __init__(self, graph, **kwargs):
        super().__init__()


def _captures(monkeypatch, graph=_Capture):
    """`torch.cuda.graph` as `graph`, beside a stand-in current stream and a
    `torch.cuda.stream` that makes no stream current: torch's own, with a
    device present, reads the current stream and sets the one it is given on
    the device, which no stand-in can be."""
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream("main"))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())


def test_each_leaf_holds_every_instance_s_context_key_and_module_path():
    attn = _leaf(
        "aiter.attention",
        ("q", _t([2, 8], "activation")),
        ("layer", ir.ContextRef(KEY)),
        ("rope", ir.ModuleRef("model.rope")),
        key=KEY,
    )
    gemm = _leaf("aiter.gemm", ("x", _t([2, 8], "activation")))

    found = ops.leaves(_graph(attn, gemm)["region"])

    by_op = {op["op"]: instances for op, instances in found.values()}
    assert by_op == {
        "aiter.attention": [
            {"layer": f"model.layers.{i}.attn", "rope": "model.rope"} for i in range(4)
        ],
        "aiter.gemm": [{}],
    }
    assert [op["occurrences"] for op, _ in found.values()] == [4, 4]


def test_stated_values_part_signatures_and_stating_nothing_keeps_the_key():
    plain = _leaf("aiter.decode", ("x", _t([2, 8], "activation")))
    csa, hca = (
        dataclasses.replace(plain, stated=(("compress_ratio", r), ("index_topk", k)))
        for r, k in ((4, 1024), (128, None))
    )

    found = ops.leaves(_graph(plain, csa, hca, layers=1)["region"])

    assert [op.get("stated") for op, _ in found.values()] == [
        None,
        {"compress_ratio": 4, "index_topk": 1024},
        {"compress_ratio": 128, "index_topk": None},
    ]
    # The key a leaf stating nothing had before any leaf stated anything.
    op, _ = next(iter(found.values()))
    leaf = {"op": "aiter.decode", "args": op["args"], "out": []}
    assert ops.signature(op) == json.dumps(leaf, sort_keys=True, separators=(",", ":"))


LIVE = {
    "kv_indptr": torch.arange(9, dtype=torch.int32),
    # Its own shape and stride, with more room than `kv_indptr`.
    "cu_seqlens_q": torch.arange(12, dtype=torch.int32)[:3],
    "slots": torch.arange(64, dtype=torch.int32)[8:],
}


@pytest.mark.parametrize(
    "slot, shape, picked",
    [
        ("kv_indptr_convert", [3], "kv_indptr"),  # a name the slot holds
        ("self", [3], "cu_seqlens_q"),  # then its own shape and stride
        ("self", [5], "kv_indptr"),  # then the tightest with room
        ("self", [40], "slots"),
    ],
)
def test_a_metadata_argument_is_a_view_of_live_metadata(slot, shape, picked):
    spec = {"shape": shape, "dtype": "torch.int32", "stride": [1], "role": "metadata"}

    name, view = ops._meta(spec, slot, LIVE)

    assert name == picked
    assert (
        view.untyped_storage().data_ptr() == LIVE[picked].untyped_storage().data_ptr()
    )
    assert torch.equal(view, LIVE[picked][: shape[0]])


def test_metadata_with_no_room_refuses_by_slot():
    spec = {"shape": [99], "dtype": "torch.int32", "stride": [1], "role": "metadata"}

    with pytest.raises(ValueError, match=r"no room for indices \[99\] torch.int32"):
        ops._meta(spec, "indices", LIVE)


def test_a_metadata_slot_that_several_ratios_lists_match_is_refused():
    runner = _Runner()
    kinds = [f"kv_indices_prefix_{k}" for k in ("swa", "csa", "hca")]
    live = {name: torch.zeros(8, dtype=torch.int32) for name in kinds}
    runner.forward_vars |= live
    stub = ops.Stub(runner, 10_000)
    spec = _t([6], "metadata", dtype="torch.int32")
    leaf = _leaf("aiter.attend", ("kv_indices_prefix", spec))
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    why = f"no table names the one of {kinds} that aiter.attend takes as kv_indices_prefix"
    assert list(views.values()) == [(why, None)]


@dataclasses.dataclass
class _Meta:
    tables: torch.Tensor
    lens: dict
    also: torch.Tensor
    owner: torch.nn.Module


def test_a_snapshot_clones_every_tensor_it_reaches_and_keeps_aliases():
    base = torch.arange(24.0)
    tables = base.view(4, 6)[:, 1:3]
    meta = _Meta(tables, {"lens": [base[2:5]]}, tables, torch.nn.Linear(2, 2))

    twin = ops._deep(meta, {})

    assert twin.also is twin.tables and twin.owner is meta.owner
    for old, new in [(tables, twin.tables), (base[2:5], twin.lens["lens"][0])]:
        assert new.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
        assert new.stride() == old.stride() and torch.equal(new, old)


def test_a_module_copy_holds_tensors_of_its_own():
    module = torch.nn.Linear(2, 2)
    module.register_buffer("cache", torch.ones(3))
    module.cos_cache = torch.full((4,), 2.0)

    twin = ops._module_copy(module)

    for name in ("weight", "bias", "cache", "cos_cache"):
        old, new = getattr(module, name), getattr(twin, name)
        assert torch.equal(old, new) and old.data_ptr() != new.data_ptr()
    assert sum(t.numel() for t in ops._own(module)) == 4 + 2 + 3 + 4


def _state(shape, slots=8):
    """DeepSeek-V4's per-request state as ATOM binds it on its runner: a field
    of an arena a request's state an entry, `[layers, slots, *shape]`, a slot
    strided by its whole entry, 256 bytes here."""
    from atom.model_ops.attentions.pool_layout.entry_arena import (
        EntryField,
        EntryMajorArena,
        SplitEntryMajorArena,
    )

    field = EntryField("st", 1, shape, torch.float32)
    arena = SplitEntryMajorArena([EntryMajorArena([field], slots, "cpu")])
    return {"v4_state_arena": arena, "v4_state": arena.view("st")}


class _Runner:
    """ATOM's runner as the stub sees it: a model whose parameters are on the
    meta device, its persistent buffers, an input preparation that writes a
    batch's blocks and slots into them and sets the forward context on them,
    between the staging gate's two ends, and a forward that raises."""

    device = torch.device("cpu")

    def __init__(self, contexts=()):
        self.pool_plan, self.kv_held = SimpleNamespace(entries={}), {}
        self.model = torch.nn.Sequential(
            *(torch.nn.Linear(3, 3, device="meta") for _ in range(2))
        )
        self.forward_vars = {"block_tables": torch.zeros(4, 8, dtype=torch.int32)}
        self.positions = torch.zeros(2, dtype=torch.int64)
        self.config = SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=dict(contexts)),
            num_kvcache_blocks=64,
        )
        self.batches, self.staged = [], []

    def _gate_staging_reuse(self):
        self.staged.append("begin")

    def _mark_staging_h2d_enqueued(self):
        self.staged.append("finish")

    def prepare_model(self, batch):
        self.batches.append(batch)
        self.staged.append(batch)
        block, slot = batch
        self.forward_vars["block_tables"].fill_(block)
        self.positions.fill_(slot)
        meta = fctx.AttentionMetaData(block_tables=self.forward_vars["block_tables"])
        context = fctx.Context(positions=self.positions)
        fctx._forward_context = fctx.ForwardContext(attn_metadata=meta, context=context)
        return torch.zeros(2, dtype=torch.int32), None, None, None, True, False

    def forward(self, batch):
        raise AssertionError("the op bench runs no forward")


def test_a_point_places_its_batch_for_its_context_keys_and_refuses_by_name(
    monkeypatch,
):
    # Two layers of 4 blocks' KV, 256 bytes a block: 1056 bytes a call, so
    # 10 copies past twice a 5000-byte cache, 5 placements of 4 blocks and 2 slots.
    layers = {f"model.layers.{i}.attn": SimpleNamespace(layer_num=i) for i in (0, 1)}
    kv = {f"layer_{i}": SimpleNamespace(k_cache=torch.zeros(64, 16, 4)) for i in (0, 1)}
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", kv)
    runner = _Runner(layers)
    found = ops.leaves(
        _graph(
            _leaf(
                "aten.nowhere.default",
                ("q", _t([2, 4], "activation")),
                ("layer", ir.ContextRef(KEY)),
                key=KEY,
            ),
            _leaf(
                "aten.add_.Tensor",
                ("self", _t([2, 8], "metadata", dtype="torch.int32")),
            ),
            layers=2,
        )["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    stub = ops.Stub(runner, 5_000)

    got = stub.point(placed, decode(2), 20, found)

    assert runner.batches == [(4 * p, 2 * p) for p in range(5)]
    assert runner.staged == [s for b in runner.batches for s in ("begin", b, "finish")]
    why = {r["op"]: r["refused"] for r in got}
    assert "'nowhere'" in why["aten.nowhere.default"]
    [meta] = [r for r in got if r["op"] == "aten.add_.Tensor"]
    assert meta["metadata"] == {"self": "block_tables"}
    assert {r["placements"] for r in got} == {5}


def test_each_placement_keeps_its_own_forward_context_and_metadata():
    runner = _Runner()
    stub = ops.Stub(runner, 10_000)
    meta = _t([2, 8], "metadata", dtype="torch.int32")
    stub.leaves = ops.leaves(
        _graph(_leaf("aten.add_.Tensor", ("self", meta)), layers=1)["region"]
    )

    for p in range(3):
        stub._prepare((4 * p, 2 * p))

    for p, (snap, views) in enumerate(stub.placed):
        [(name, view)] = views.values()
        assert name == "block_tables"
        assert set(snap.attn_metadata.block_tables.flatten().tolist()) == {4 * p}
        assert set(view.flatten().tolist()) == {4 * p}
        assert snap.context.positions.tolist() == [2 * p] * 2


def test_leaves_share_a_metadata_view_s_clone_and_placements_share_it_unchanged():
    runner = _Runner()
    runner.forward_vars["scratch"] = torch.zeros(6)
    stub = ops.Stub(runner, 10_000)
    tables = _t([2, 8], "metadata", dtype="torch.int32")
    scratch = ("out", _t([6], "metadata"))
    stub.leaves = ops.leaves(
        _graph(
            _leaf("aten.add.Tensor", ("self", tables), scratch),
            _leaf("aten.mul.Tensor", ("self", tables), scratch),
            layers=1,
        )["region"]
    )

    for p in range(2):
        stub._prepare((4 * p, 2 * p))

    def views(p, path):
        return [v for (_, at), (_, v) in stub.placed[p][1].items() if at == path]

    # both leaves read one clone at a placement; the block tables changed
    # between placements, the scratch did not
    (a0, b0), (a1, b1) = views(0, "self"), views(1, "self")
    assert a0 is b0 and a1 is b1 and a0 is not a1
    assert len({id(v) for p in (0, 1) for v in views(p, "out")}) == 1


def test_a_leaf_timed_after_a_copy_into_its_metadata_reads_the_prepared_values(
    monkeypatch,
):
    # ATOM's metadata upload: a `copy_` whose destination binds by shape to
    # `cu_seqlens_q` and whose source to `decode_src`, timed before the
    # attention leaf that reads `cu_seqlens_q` from the forward context
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    cu = torch.tensor([0, 4, 9], dtype=torch.int32)
    meta = functools.partial(fctx.AttentionMetaData, cu_seqlens_q=cu)
    monkeypatch.setattr(fctx, "AttentionMetaData", meta)
    runner = _Runner()
    runner.forward_vars["decode_src"] = torch.zeros(16, dtype=torch.int32)
    seen = []

    def attention(**kwargs):
        seen.append(fctx.get_forward_context().attn_metadata.cu_seqlens_q.tolist())

    def function(name):
        return torch.ops.aten.copy_.default if name.startswith("aten.") else attention

    upload = [(s, _t([3], "metadata", dtype="torch.int32")) for s in ("self", "src")]
    found = ops.leaves(
        _graph(
            _leaf("aten.copy_.default", *upload),
            _leaf("attention", ("q", _t([2, 4], "activation"))),
            layers=1,
        )["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    _captures(monkeypatch)
    monkeypatch.setattr(
        torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None)
    )
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda enable_timing: SimpleNamespace(
            record=lambda: None, synchronize=lambda: None, elapsed_time=lambda e: 1.0
        ),
    )
    stub = ops.Stub(runner, 5_000)
    with (
        patch.object(ops, "_function", side_effect=function),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
    ):
        upload, timed = stub.point(placed, decode(2), 20, found)

    assert upload["metadata"] == {"self": "cu_seqlens_q", "src": "decode_src"}
    assert "refused" not in timed and seen
    assert {tuple(s) for s in seen} == {(0, 4, 9)}


def test_an_operator_s_leaves_share_what_it_writes_across_placements():
    # as DeepSeek-V4's decode leaves share ATOM's HCA workspace; another
    # operator's writes and the readers' views are cloned apart
    runner = _Runner()
    runner.forward_vars["scratch"] = torch.zeros(6)
    stub = ops.Stub(runner, 10_000)
    scratch = ("self", _t([6], "metadata"))
    stub.leaves = ops.leaves(
        _graph(
            _leaf("aten.add_.Tensor", scratch, ("other", _t([6], "activation"))),
            _leaf("aten.add_.Tensor", scratch, ("other", _t([1], "activation"))),
            _leaf("aten.fill_.Scalar", scratch),
            _leaf("aten.add.Tensor", scratch),
            layers=1,
        )["region"]
    )

    for p in range(2):
        stub._prepare((4 * p, 2 * p))

    by_op = collections.defaultdict(set)
    for _, views in stub.placed:
        for (sig, _), (_, view) in views.items():
            by_op[stub.leaves[sig][0]["op"]].add(id(view))
    assert len(stub.leaves) == 4 and len(by_op["aten.add_.Tensor"]) == 1
    assert len(set.union(*by_op.values())) == 3
    assert ops._writes("aten.select.int") == set()  # a view writes nothing


def _measuring(monkeypatch):
    """A stand-in runner `measure` builds, a rule that refuses a batch of two
    rows, and two points of two leaves each: two rows, then four. A leaf times
    1 ns, with or without a device to time it on."""
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    runner = _Runner()
    runner.exit = lambda: runner.batches.append("exit")

    def batch(view, block, slot):
        if len(view["rows"]) == 2:
            raise ValueError("no room for 2 rows")
        return len(view["rows"]), slot

    placed = SimpleNamespace(block_size=16, batch=batch)
    monkeypatch.setattr(ops, "_runner", lambda config, rank: runner)
    monkeypatch.setattr(
        "compass.engines.atom.bench.replay.ReplayRule", lambda c: placed
    )
    x = ("self", _t([2, 3], "activation"))
    found = ops.leaves(
        _graph(_leaf("aten.neg.default", x), _leaf("aten.abs.default", x))["region"]
    )
    return runner, [(decode(2), 20, found), (decode(4), 20, found)]


def test_a_shape_the_rule_refuses_refuses_its_leaves_and_the_next_is_measured(
    monkeypatch, tmp_path
):
    runner, todo = _measuring(monkeypatch)
    journal = tmp_path / "points.jsonl"
    monkeypatch.setenv(ops.JOURNAL, str(journal))

    got = ops.measure(None, todo, 10_000)

    lines = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [r.get("refused") for r in lines] == [r.get("refused") for r in got]
    assert [(r["shape"], r["op"], r.get("refused")) for r in got] == [
        (str(decode(2)), "aten.neg.default", "ValueError: no room for 2 rows"),
        (str(decode(2)), "aten.abs.default", "ValueError: no room for 2 rows"),
        (str(decode(4)), "aten.neg.default", None),
        (str(decode(4)), "aten.abs.default", None),
    ]
    assert {b[0] for b in runner.batches[:-1]} == {4}
    assert runner.batches[-1] == "exit"


def test_measure_times_a_point_atom_prepared_and_runs_no_forward(monkeypatch):
    # ATOM's runner and its model both raise on a forward; a GEMM over two
    # layers is timed on random weights, one a layer, on what ATOM prepared:
    # its 60 bytes a call pass twice a 30-byte cache in 2 copies.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    runner.exit = lambda: None
    runner.model.forward = runner.forward
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    monkeypatch.setattr(ops, "_runner", lambda config, rank: runner)
    monkeypatch.setattr(
        "compass.engines.atom.bench.replay.ReplayRule", lambda c: placed
    )
    monkeypatch.setattr(ops, "_kernels", lambda fn, kwargs: (["k"], [None], 1.0))
    timed = []
    monkeypatch.setattr(
        ops, "_replay", lambda fn, calls, *_: timed.append(calls) or [1.0] * ops.REPEATS
    )
    mm = _leaf(
        "aten.mm.default",
        ("self", _t([2, 3], "activation")),
        ("mat2", _t([3, 3], "weight")),
    )
    found = ops.leaves(_graph(mm, layers=2)["region"])

    [record] = ops.measure(None, [(decode(2), 20, found)], 30)

    assert "refused" not in record and record["cold_ns"] == 1.0
    assert runner.staged == [s for b in runner.batches for s in ("begin", b, "finish")]
    assert record["placements"] == len(runner.batches) > 0
    weights = {id(kwargs["mat2"]) for kwargs, _ in timed[0]}
    assert len(weights) == 2


def test_an_error_in_atom_s_preparation_fails_measure_with_that_error(monkeypatch):
    runner, todo = _measuring(monkeypatch)

    def prepare_model(batch):
        runner.batches.append(batch)
        raise ValueError("cannot begin: owner is active")

    runner.prepare_model = prepare_model

    with pytest.raises(ValueError, match="cannot begin: owner is active") as raised:
        ops.measure(None, todo, 10_000)
    assert raised.value.__notes__ == [f"measuring {decode(4)} at context 20"]
    assert runner.batches == [(4, 0), "exit"]


class _Launches:
    """A Triton kernel that records the grid of each launch and runs nothing."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return lambda *args, **kwargs: None


def test_a_decode_point_takes_an_integer_affine_in_the_context_at_its_own(
    monkeypatch,
    rule,  # noqa: F811
):
    kernel = _Launches()
    # ATOM launches the kernel through aiter's fast launcher, bound at import.
    monkeypatch.setattr(block_convert, "_kv_indices_launch", kernel)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})

    def call(stub, op, sig, instances, n):
        kwargs, _ = stub._copy(op, sig, instances, 0)
        ops._function(op["op"])(**kwargs)
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    runner = _Runner()
    stub = ops.Stub(runner, 10_000)
    ints = [_t(shape, "metadata", dtype="torch.int32") for shape in ([2, 8], [16], [3])]
    leaf = _leaf(
        "atom.utils.block_convert:kv_indices_generate_triton",
        *zip(("block_tables", "kv_indices_convert", "kv_indptr_convert"), ints),
        ("ratio", 1),
        ("max_ctx_len", ir.Affine(1, 0)),
    )
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )

    [record] = stub.point(placed, decode(2), 8192, found)

    # ATOM's own step at decode B = 2, context 8192 passes its rows' longest
    # context.
    batch = rule(max_model_len=8192).batch(_line([[1, 8192, True]] * 2))
    tables = torch.zeros(2, 8, dtype=torch.int32)
    block_convert.kv_indices_generate_triton(
        tables, tables, tables, 1, batch.context_lens.max()
    )
    assert "refused" not in record
    assert kernel.grids == [(2, 2), (2, 2)]


def test_a_v41_prefill_past_cached_tokens_scores_on_a_plane_its_rows_blocks_wide(
    monkeypatch,
):
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )
    from atom.model_ops.deepseek_v41.unit_table import unit_table

    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    taken = []

    def call(stub, op, sig, instances, n):
        taken.append(stub._copy(op, sig, instances, 0)[0])
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    geometry = V41PoolGeometry(
        1, ((0, 2),), 128, 4, 512, 32, layer_ratios=(2,), index_block_rows=8
    )
    runner, i32, I32 = _Runner(), torch.int32, "torch.int32"
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars |= {
        "logits": torch.zeros(256 * 640),
        "tiles": torch.zeros(256 * 80, dtype=i32),
    }
    step = SimpleNamespace(visible={r: torch.zeros(256, dtype=i32) for r in (1, 2)})
    # its cache's tables, and the layer whose 80 candidate blocks bound a list
    pick = SimpleNamespace(table=torch.zeros(256, 80, dtype=i32))
    pick.context, tiles = torch.zeros(256, dtype=i32), runner.forward_vars["tiles"]
    runner.model.append(_picker(80))
    step.tiles, step.candidates = {}, {}
    cache = SimpleNamespace(
        unit_tiles=lambda step, ratio: tiles, candidate_blocks=lambda *a: pick
    )
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        fctx._forward_context.attn_metadata.step = step
        fctx._forward_context.attn_metadata.cache = cache
        return out

    runner.prepare_model = prepare_model

    def scorer(bounds, ratio, width):  # as a prefill of 256 tokens traced it
        leaf = _leaf(
            ops._LOGITS,
            ("out_logits", _t([256, width], "metadata")),
            ("context_lens", _t([256], bounds, dtype=I32)),
            ("kv_indices", _t([256, width // 8], bounds, dtype=I32)),
            ("max_model_len", width),
        )
        return dataclasses.replace(leaf, stated=(("compress_ratio", ratio),))

    rows = [_t([256], "metadata", dtype=I32)] * 2
    top_k = _leaf(
        ops._TOPK,
        ("logits", _t([256, 128], "metadata")),
        *zip(("row_starts", "row_ends"), rows),
        ("stride0", 128),
    )
    # its row bounds ATOM's, caching none; a candidate list's, 640 wide; top-k
    graph = _graph(scorer("metadata", 2, 128), scorer("activation", 1, 640), top_k)
    found = ops.leaves(graph["region"])
    placed = SimpleNamespace(block_size=128, batch=lambda *a: a[1:])
    got = [
        ops.Stub(runner, 10_000).point(placed, prefill(256, 1), context, found)
        for context in (None, 1024)
    ]

    # ATOM's tile table past 1024 cached tokens: the 10 blocks its row reaches
    units = geometry.index_blocks_per_page(2)
    tiles = unit_table(torch.zeros(1, 10, dtype=i32), torch.zeros(0, dtype=i32), units)
    width = tiles.shape[1] * geometry.index_block_rows
    planes = [c.get("max_model_len", c.get("stride0")) for c in taken]
    assert planes == [128, 640, 128, width, 640, width] and width == 640
    rows = [c.get("out_logits", c.get("logits")).stride(0) for c in taken]
    assert rows == planes and taken[3]["kv_indices"].shape == (256, tiles.shape[1])
    assert [r[2]["metadata"]["row_ends"] for r in got] == ["step.visible.2"] * 2

    # the FP4 index plane packs its logits over the whole block table, the
    # candidate pick's block maxima flat, which no context widens
    runner.attn_metadata_builder.geometry = dataclasses.replace(
        geometry, index_dim=128, index_fp4=True, index_layout="preshuffle"
    )
    maxima = _leaf(
        ops._MAXIMA,
        ("logits", _t([256 * 128], "metadata")),
        ("visible", _t([256], "metadata", dtype=I32)),
        ("maxima", _t([256 * 16], "activation")),
        ("blocks", 16),
    )
    found = ops.leaves(_graph(scorer("metadata", 2, 128), maxima)["region"])
    taken.clear()
    ops.Stub(runner, 10_000).point(placed, prefill(256, 1), 1024, found)
    assert [c.get("max_model_len", c.get("blocks")) for c in taken] == [128, 16]


def _picker(k):
    """V4.1's index layer 0, at ratio 1, picking `k` candidate blocks of 8 rows."""
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    picker = torch.nn.Module()
    picker.spec = LayerAttentionSpec(0, 1, AttentionMode.FULL, candidate_owner=0)
    picker.block_size, picker.topk_blocks = 8, k
    return picker


def _v41_index(monkeypatch, visible, leaves, shape, context, fp4=False):
    """Each of `leaves`' first call at `shape` and `context` on V4.1's FP8
    plane, or its FP4 one, a PAGE of 32 tokens 4 index blocks at ratio 1,
    under a pick of 4 candidate blocks, its step's rows seeing `visible` on
    blocks 3, 1 and 0, 2; ATOM's cache binds its tables by its kernels' torch
    twins. On FP4 the step packs its rows 64 columns apart."""
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )
    from atom.model_ops.deepseek_v41 import candidate_table as ct
    from tests.models.deepseek_v41.reference_unit_table import unit_table_reference

    monkeypatch.setattr(ct, "candidate_block_table", ct.candidate_block_table_reference)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    taken, i32 = [], torch.int32

    def call(stub, op, sig, instances, n):
        taken.append(stub._copy(op, sig, instances, 0)[0])
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    runner = _Runner()
    runner.model.append(_picker(4))
    geometry = V41PoolGeometry(1, ((0, 1),), 32, 4, 512, 32, layer_ratios=(1,))
    if fp4:  # whole 128-dim K tiles on 8-row pages
        geometry = dataclasses.replace(
            geometry,
            index_dim=128,
            index_block_rows=8,
            index_fp4=True,
            index_layout="preshuffle",
        )
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(128)
    runner.forward_vars["block_tables"] = torch.zeros(64, dtype=i32)
    cache = SimpleNamespace(
        unit_tiles=lambda s, r: unit_table_reference(s.block_tables, s.batch_ids, 4),
        candidate_blocks=lambda s, source, r: ct.bind_candidates(
            s.candidates[source], s.block_tables, s.batch_ids, 4, s.visible[r],
            rows_per_block=8,
        ),  # fmt: skip
    )
    step = SimpleNamespace(
        visible={1: torch.tensor(visible, dtype=i32)},
        block_tables=torch.tensor([[3, 1], [0, 2]], dtype=i32),
        batch_ids=(torch.arange(len(visible)) % 2).int(),
        tiles={},
        candidates={},
    )
    if fp4:  # the scorer workspace's row starts and maxima, 8 blocks a row
        cache.workspace = SimpleNamespace(
            row_starts=lambda rows: torch.arange(rows + 1, dtype=i32),
            packed_maxima=lambda: torch.full((16,), 7.0),
        )
        step.planned_host = {"v41_score_bands_1": ((0, len(visible)),)}
        step.planned = {
            f"v41_score_{name}_1": torch.arange(len(visible), dtype=i32) * apart
            for name, apart in (("offsets", 64), ("block_offsets", 8))
        }
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        fctx._forward_context.attn_metadata.step = step
        fctx._forward_context.attn_metadata.cache = cache
        return out

    runner.prepare_model = prepare_model
    found = ops.leaves(_graph(*leaves, layers=1)["region"])
    placed = SimpleNamespace(block_size=32, batch=lambda *a: a[1:])
    ops.Stub(runner, 10_000).point(placed, shape, context, found)
    return taken


def test_v41_index_leaves_take_the_tables_atom_s_forward_writes_for_their_step(
    monkeypatch,
):
    I32 = "torch.int32"

    def scorer(bounds, width):  # at decode B=2, ratio 1
        leaf = _leaf(
            ops._LOGITS,
            ("out_logits", _t([2, width], "metadata")),
            ("context_lens", _t([2], bounds, dtype=I32)),
            ("kv_indices", _t([2, width // 8], bounds, dtype=I32)),
            ("max_model_len", width),
        )
        return dataclasses.replace(leaf, stated=(("compress_ratio", 1),))

    def top_k(logits, width):
        bounds = [_t([2], "activation", dtype=I32)] * 2
        return _leaf(
            ops._TOPK,
            ("logits", _t([2, width], logits)),
            *zip(("row_starts", "row_ends"), bounds),
            ("stride0", width),
        )

    picked = "atom.model_ops.deepseek_v41.candidate_table:candidate_block_table"
    picked = _leaf(picked, ("candidates", _t([2, 4], "activation", dtype=I32)))
    # the page-wide scorer, a candidate list's and its top-k, the pick's top-k
    leaves = scorer("metadata", 64), scorer("activation", 32), top_k("metadata", 32)
    leaves += top_k("activation", 8), picked
    # rows seeing 50 and 20 compressed rows: 7 and 3 blocks of 8
    page, listed, its, pick, kept = _v41_index(
        monkeypatch, [50, 20], leaves, decode(2), 64
    )

    assert page["kv_indices"].tolist() == [
        [12, 13, 14, 15, 4, 5, 6, 7],
        [0, 1, 2, 3, 8, 9, 10, 11],
    ]
    # 4 of the first row's 7 blocks, its newest last, and the second's 3
    assert kept["candidates"].tolist() == [[0, 2, 4, 6], [0, 1, 2, -1]]
    assert listed["kv_indices"].tolist() == [[12, 14, 4, 6], [0, 1, 2, 0]]
    assert listed["context_lens"].tolist() == [26, 20]
    assert its["row_starts"].tolist() == its["row_ends"].tolist() == [26, 20]
    assert pick["row_starts"].tolist() == pick["row_ends"].tolist() == [7, 3]


def test_v41_fp4_candidate_leaves_take_the_tables_atom_s_forward_writes(monkeypatch):
    I32, fp4 = "torch.int32", "aiter.ops.flydsl.kernels.mqa_logits."
    fp4 += "pa_mqa_logits_fp4_rowgroup:flydsl_pa_mqa_logits_fp4_rowgroup"
    ends, staged = _t([2], "activation", dtype=I32), _t([2], "metadata", dtype=I32)
    table = _t([2, 4], "activation", dtype=I32)
    starts = ("query_start_loc", _t([3], "metadata", dtype=I32))
    listed = _leaf(fp4, ("block_tables", table), starts, ("row_ends", ends))
    # whole contexts: each request's PAGE table and its rows' bounds
    paged = _leaf(
        fp4,
        ("block_tables", _t([2, 2], "metadata", dtype=I32)),
        ("row_ends", staged),
    )

    def top_k(logits, starts, packed):
        return _leaf(
            ops._TOPK,
            ("logits", logits),
            *[("row_starts", starts), ("row_ends", ends), ("packed_rows", packed)],
        )

    flat = _t([2, 16], "metadata", [0, 1])  # each row the whole packed buffer
    maxima = _leaf(
        ops._MAXIMA,
        *[("logits", _t([128], "metadata")), ("visible", staged)],
        *[("maxima", _t([16], "metadata")), ("packed", (staged, staged))],
    )
    picked = "atom.model_ops.deepseek_v41.candidate_table:candidate_block_table"
    picked = _leaf(picked, ("candidates", _t([2, 4], "activation", dtype=I32)))
    # a candidate list's scorer and its top-k; the pick's block maxima and its
    # top-k, on packed rows; the kept blocks' table build; a whole-context scorer
    leaves = listed, top_k(_t([2, 32], "metadata"), ends, False), maxima
    leaves += top_k(flat, staged, True), picked, paged
    records = []
    monkeypatch.setattr(ops, "_journal", lambda path, got: records.extend(got) or got)
    # rows seeing 50 and 20 compressed rows: 7 and 3 blocks of 8
    listed, its, maxima, pick, kept, paged = _v41_index(
        monkeypatch, [50, 20], leaves, decode(2), 64, fp4=True
    )

    assert kept["candidates"].tolist() == [[0, 2, 4, 6], [0, 1, 2, -1]]
    assert listed["block_tables"].tolist() == [[12, 14, 4, 6], [0, 1, 2, 0]]
    assert listed["row_ends"].tolist() == [26, 20]
    assert listed["query_start_loc"].tolist() == [0, 1, 2]
    assert its["row_starts"].tolist() == its["row_ends"].tolist() == [26, 20]
    # the pick's rows 64 columns and 8 blocks apart, its maxima the workspace's
    assert [t.tolist() for t in maxima["packed"]] == [[0, 64], [0, 8]]
    assert pick["row_starts"].tolist() == [0, 8]
    assert pick["row_ends"].tolist() == [7, 3]
    assert records[3]["metadata"]["logits"] == "workspace._maxima"
    # a whole context's table is its request's PAGE table
    assert paged["block_tables"].tolist() == [[3, 1], [0, 2]]


def test_v41_fp4_whole_context_leaves_take_their_ratio_s_bounds_and_packed_starts(
    monkeypatch,
):
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )

    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *a: {})
    I32, i32 = "torch.int32", torch.int32
    # PAGEs of 32 tokens, a block table 2 of them: at ratio 1 4 index blocks a
    # PAGE and planes 64 rows wide, at ratio 2 2 blocks and 32 rows
    geometry = V41PoolGeometry(
        2, ((0, 1), (1, 2)), 32, 4, 512, 128, layer_ratios=(1, 2),
        index_block_rows=8, index_fp4=True,
    )  # fmt: skip
    runner = _Runner()
    runner.attn_metadata_builder = SimpleNamespace(
        geometry=geometry, block_table_cols=2
    )
    # two rows, laid out in the packed logits a plane's width apart
    step = SimpleNamespace(
        batch_ids=torch.arange(2, dtype=i32),
        visible={r: torch.tensor([50, 20], dtype=i32) // r for r in (1, 2)},
        planned={
            f"v41_score_offsets_{r}": torch.tensor([0, 64 // r], dtype=i32)
            for r in (1, 2)
        },
    )
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        fctx._forward_context.attn_metadata.step = step
        fctx._forward_context.attn_metadata.cache = SimpleNamespace()
        return out

    runner.prepare_model = prepare_model
    rows = _t([2], "metadata", dtype=I32)
    plan = "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup:"

    def scorer(blocks):  # its plan's index blocks a PAGE: the ratio's
        return _leaf(
            ops._FP4,
            ("plan", Reduced(f"{plan}Fp4MqaPlan", (("pages_per_block", blocks),))),
            *[("row_ends", rows), ("out", _t([128], "metadata"))],
            ("out_offsets", rows),
        )

    def top_k(width, packed=True):  # its rows standing for a plane that wide
        return _leaf(
            ops._TOPK,
            ("logits", _t([2, 128] if packed else [2, width], "metadata")),
            *[("row_starts", rows), ("row_ends", rows)],
            ("stride0", 0 if packed else width),
            *[("plane_width", width if packed else None), ("packed_rows", packed)],
        )

    # each ratio's scorer and top-k, packed, and ratio 2's on rows of their own
    leaves = scorer(2), top_k(32), scorer(4), top_k(64), top_k(32, packed=False)
    found = ops.leaves(_graph(*leaves, layers=1)["region"])
    placed = SimpleNamespace(block_size=32, batch=lambda *a: a[1:])
    got = ops.Stub(runner, 10_000).point(placed, decode(2), 64, found)

    slots = "row_starts", "row_ends", "out_offsets"
    named = [{s: r["metadata"][s] for s in slots if s in r["metadata"]} for r in got]
    # each row's logits' start in the packed buffer, as ATOM's step lays it out
    starts = "step.planned.v41_score_offsets_{}".format
    assert named == [
        {"row_ends": "step.visible.2", "out_offsets": starts(2)},
        {"row_starts": starts(2), "row_ends": "step.visible.2"},
        {"row_ends": "step.visible.1", "out_offsets": starts(1)},
        {"row_starts": starts(1), "row_ends": "step.visible.1"},
        {"row_starts": "step.visible.2", "row_ends": "step.visible.2"},
    ]


@pytest.mark.parametrize(
    "top_k, slot",
    [
        ("aiter.ops.flydsl.topk.topk_per_row:flydsl_top_k_per_row_decode", "seq_lens"),
        (ops._PICK, "seqLens"),
    ],
)
def test_a_v41_top_k_s_staged_bounds_are_its_ratio_s_with_and_without_its_scorer(
    monkeypatch, top_k, slot
):
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *a: {})
    runner, rows = _Runner(), _t([2], "metadata", dtype="torch.int32")
    # V4.1's FP8 index plane at ratios 1 and 2, PAGEs of 32 tokens
    geometry = SimpleNamespace(layer_ratios=(1, 2), rows_per_page=lambda r: 32 // r)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    visible = {r: torch.tensor([50, 20], dtype=torch.int32) // r for r in (1, 2)}
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        fctx._forward_context.attn_metadata.step = SimpleNamespace(visible=visible)
        return out

    def stating(op, ratio):
        said = (("compress_ratio", ratio),) if ratio else ()
        return dataclasses.replace(op, stated=said)

    def top(width, ratio=None):  # as aiter's decode top-k launches it
        plane = ("logits", _t([2, width], "metadata"))
        return stating(_leaf(top_k, plane, (slot, rows), ("stride0", width)), ratio)

    runner.prepare_model = prepare_model
    # ratio 2's scorer, its logits 32 wide
    scorer = stating(_leaf(ops._LOGITS, ("out_logits", _t([2, 32], "metadata"))), 2)
    placed, bound = SimpleNamespace(block_size=32, batch=lambda *a: a[1:]), []
    # each top-k stating its ratio, alone; ratio 2's stating none beside its
    # scorer, and alone
    for leaves in [(top(64, 1), top(32, 2)), (scorer, top(32)), (top(32),)]:
        found = ops.leaves(_graph(*leaves, layers=1)["region"])
        got = ops.Stub(runner, 10_000).point(placed, decode(2), 64, found)
        bound += [r["metadata"][slot] for r in got if r["op"] == top_k]

    assert bound[:3] == ["step.visible.1", "step.visible.2", "step.visible.2"]
    told = bound[3].rpartition("cannot tell which ratio's ")[-1]
    assert told == "scorer writes its 32-wide logits: trace its shape again"


def test_the_v41_candidate_lift_leaves_its_selection_as_built_past_twice_the_kept(
    monkeypatch,
):
    from atom.model_ops.deepseek_v41.candidate_table import (
        lift_candidate_selection_reference as lift,
    )

    I32 = "torch.int32"
    leaf = _leaf(
        "atom.model_ops.deepseek_v41.candidate_table:lift_candidate_selection",
        ("selected", _t([2, 16], "activation", dtype=I32)),
        ("candidates", _t([2, 4], "activation", dtype=I32)),
        ("rows_per_block", 8),
    )
    # rows seeing 64 and 20 compressed rows: 8 blocks of 8, twice the 4 the
    # pick keeps, and 3
    [call] = _v41_index(monkeypatch, [64, 20], (leaf,), decode(2), 64)

    # the lift rewrites its selection in place, and the bench calls a copy
    # again: each call reads the columns the copy was built with
    built = call["selected"].clone()
    lift(call["selected"], call["candidates"], rows_per_block=8)
    assert torch.equal(call["selected"], built)
    # 4 of the first row's 8 blocks from block 0, its newest last
    assert call["candidates"].tolist() == [[0, 3, 5, 7], [0, 1, 2, -1]]


def test_a_v41_prefill_past_cached_tokens_picks_candidates_off_its_rows_blocks(
    monkeypatch,
):
    # as a prefill of 256 tokens traced them: 8 PAGEs, 32 index blocks
    pick = _leaf(
        "aiter._top_k_per_row_decode.default",
        ("logits", _t([256, 32], "activation")),
        ("seqLens", _t([256], "activation", dtype="torch.int32")),
        ("stride0", 32),
    )
    tables = _t([1, 8], "metadata", [64, 1], "torch.int32")
    units = "atom.model_ops.deepseek_v41.unit_table:unit_table"
    units = _leaf(units, ("block_tables", tables))
    visible = list(range(1025, 1281))  # past 1024 cached tokens

    leaves = pick, units
    pick, units = _v41_index(monkeypatch, visible, leaves, prefill(256, 1), 1024)

    # its rows reach 40 PAGEs: 160 index blocks
    assert pick["logits"].shape == (256, 160) and pick["stride0"] == 160
    assert pick["seqLens"].tolist() == [-(-v // 8) for v in visible]
    assert units["block_tables"].shape == (1, 40)


@pytest.mark.parametrize(
    "ranked, llc, copies",
    [(True, 10_000, 47), (False, 10_000, 47), (True, 150, 1)],
    ids=["top_k", "scorer", "one_call_past_the_cache"],
)
def test_a_v41_fp4_packed_plane_counts_draws_and_copies_its_rows_from_their_starts(
    ranked, llc, copies
):
    # V4.1's FP4 packed logits, 200 float32 flat, rows seeing 50, 20, 0 and 30
    # rows packed 64 apart, as ATOM lays them out: a whole context's top-k
    # ranks them, its scorer writes them. At twice a cache of 20000 bytes its
    # copies sit a 256-column run apart in one buffer, a ranked one drawn; a
    # call past twice a cache of 150 bytes takes one, its run cut at its end
    runner = _Runner()
    geometry = SimpleNamespace(
        layer_ratios=(1,), rows_per_page=lambda r: 32,
        index_fp4=True, index_blocks_per_page=lambda r: 4,
    )  # fmt: skip
    runner.attn_metadata_builder = SimpleNamespace(
        geometry=geometry, block_table_cols=2
    )
    starts, bounds = [0, 64, 128, 128], [50, 20, 0, 30]
    held = runner.forward_vars
    held["logits"] = torch.zeros(200)
    held["row_starts"] = held["out_offsets"] = torch.tensor(starts).int()
    held["row_ends"] = torch.tensor(bounds).int()
    rows = _t([4], "metadata", dtype="torch.int32")
    top_k = _leaf(
        ops._TOPK,
        *[("logits", _t([4, 200], "metadata", [0, 1])), ("row_starts", rows)],
        *[("row_ends", rows), ("packed_rows", True)],
    )
    scorer = _leaf(
        ops._FP4,
        *[("out", _t([200], "metadata")), ("out_offsets", rows)],
        ("row_ends", rows),
    )
    leaf, slot = (top_k, "logits") if ranked else (scorer, "out")
    stub = ops.Stub(runner, llc)
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])
    stub._prepare((0, 0))
    [(sig, (op, instances))] = stub.leaves.items()

    n, size, _, _ = stub._plan(op, instances, {}, 4, 4, sig=sig, decode=True)
    planes = [stub._copy(op, sig, instances, c)[0][slot] for c in range(n)]
    runs = [p.as_strided((min(256, ops._room(p)),), (1,)) for p in planes]

    assert (n, size) == (copies, 4 * sum(bounds) + 32)
    assert len({p.untyped_storage().data_ptr() for p in planes}) == 1
    assert [p.storage_offset() for p in planes] == [256 * c for c in range(n)]
    spans = [(s, s + b) for s, b in zip(starts, bounds) if b]
    drawn = [r[a:b].ne(0).all() for r in runs for a, b in spans]
    assert all(drawn) if ranked else not any(drawn)
    assert all(r[a:b].eq(0).all() for r in runs for a, b in ((50, 64), (84, 128)))
    assert all(r[158:].eq(0).all() for r in runs)


@pytest.mark.parametrize("ranked", [True, False], ids=["top_k", "scorer"])
def test_a_v41_fp4_unpacked_plane_counts_draws_and_copies_its_rows_as_fp8_s(ranked):
    # V4.1's FP4 plane left unpacked, [4, 1024] float32, a row a stride apart,
    # as a candidate list's or a prefill tail's scorer writes it and its top-k
    # ranks it: rows reading 100 to 120 columns, at twice a cache of 20000
    # bytes, take 12 copies 128 columns apart, 8 to a buffer, as on FP8
    runner = _Runner()
    geometry = SimpleNamespace(
        layer_ratios=(1,), rows_per_page=lambda r: 32,
        index_fp4=True, index_blocks_per_page=lambda r: 4,
    )  # fmt: skip
    runner.attn_metadata_builder = SimpleNamespace(
        geometry=geometry, block_table_cols=2
    )
    bounds = [100, 120, 110, 120]
    runner.forward_vars["logits"] = torch.zeros(4, 1024)
    runner.forward_vars["row_ends"] = torch.tensor(bounds).int()
    plane, rows = _t([4, 1024], "metadata"), _t([4], "metadata", dtype="torch.int32")
    leaf = _leaf(ops._FP4, ("out", plane), ("row_ends", rows))
    if ranked:
        leaf = _leaf(
            ops._TOPK, ("logits", plane), ("row_ends", rows), ("packed_rows", False)
        )
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])
    stub._prepare((0, 0))
    [(sig, (op, instances))] = stub.leaves.items()

    n, size, _, _ = stub._plan(op, instances, {}, 4, 4, sig=sig, decode=True)
    slot = "logits" if ranked else "out"
    planes = [stub._copy(op, sig, instances, c)[0][slot] for c in range(n)]

    assert (n, size) == (12, 4 * sum(bounds) + 16)
    assert len({p.untyped_storage().data_ptr() for p in planes}) == 2
    assert [p.storage_offset() for p in planes] == [128 * (c % 8) for c in range(n)]
    reach = list(enumerate(bounds))
    assert all(p[r, :b].ne(0).all() == ranked for p in planes for r, b in reach)
    assert all(p[r, b:128].eq(0).all() for p in planes for r, b in reach)


def test_v41_fp4_pick_s_block_maxima_and_top_k_count_and_rank_their_packed_rows(
    monkeypatch,
):
    # the candidate pick's block maxima over packed logits, 128 float32 flat,
    # rows seeing 50 and 20 rows 64 apart, writing their 7 and 3 blocks of 8
    # rows 8 apart into packed maxima, 16 flat, and its top-k ranking those
    I32 = "torch.int32"
    staged = _t([2], "metadata", dtype=I32)
    maxima = _leaf(
        ops._MAXIMA,
        *[("logits", _t([128], "metadata")), ("visible", staged)],
        *[("maxima", _t([16], "metadata")), ("block_size", 8)],
        ("packed", (staged, staged)),
    )
    pick = _leaf(
        ops._TOPK,
        *[("logits", _t([2, 16], "metadata", [0, 1])), ("row_starts", staged)],
        *[("row_ends", _t([2], "activation", dtype=I32)), ("packed_rows", True)],
    )
    plans, plan = [], ops.Stub._plan

    def planning(stub, *args, **kwargs):
        plans.append(plan(stub, *args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(ops.Stub, "_plan", planning)
    maxima, pick = _v41_index(
        monkeypatch, [50, 20], [maxima, pick], decode(2), 64, fp4=True
    )

    # their rows' columns, and blocks, beside 8 bytes of each row slot
    assert [p[:2] for p in plans] == [(59, 4 * 70 + 4 * 10 + 24), (256, 4 * 10 + 16)]
    logits, ranked = maxima["logits"], pick["logits"][0]
    written = maxima["maxima"].untyped_storage().data_ptr()
    assert logits.untyped_storage().data_ptr() != written
    assert logits[:50].ne(0).all() and logits[64:84].ne(0).all()
    assert logits[50:64].eq(0).all() and logits[84:].eq(0).all()
    assert maxima["maxima"].eq(0).all()  # written, not drawn
    assert ranked[:7].ne(0).all() and ranked[8:11].ne(0).all()
    assert ranked[7:8].eq(0).all() and ranked[11:].eq(0).all()


def _on_arch(monkeypatch, arch):
    """This device's arch `arch`, as Compass and aiter's decode top-k rule read
    it, the rule's card an MI355X of 256 CUs, with aiter's FlyDSL switch unset."""
    monkeypatch.setattr(
        "compass.engines.atom.capture.forward.device_arch", lambda: arch
    )
    monkeypatch.setattr("aiter.ops.topk_decode_gate.get_gfx_runtime", lambda: arch)
    monkeypatch.setattr("aiter.ops.topk_decode_gate.get_cu_num_device", lambda i: 256)
    monkeypatch.delenv("AITER_DISABLE_FLYDSL_TOPK_DECODE", raising=False)


def _pick(monkeypatch, arch, k, env=None):
    """V4.1's pick's HIP top-k of k as a prefill of 256 tokens traced it, 32
    index blocks, on `arch` with aiter's FlyDSL switch at `env`; and the list
    each point's records go to."""
    _on_arch(monkeypatch, arch)
    if env:
        monkeypatch.setenv("AITER_DISABLE_FLYDSL_TOPK_DECODE", env)
    records, I32 = [], "torch.int32"
    monkeypatch.setattr(ops, "_journal", lambda path, got: records.extend(got) or got)
    pick = _leaf(
        ops._PICK,
        *[("logits", _t([256, 32], "activation")), ("next_n", 1)],
        ("seqLens", _t([256], "activation", dtype=I32)),
        ("indices", _t([256, k], "activation", dtype=I32)),
        *[("numRows", 256), ("stride0", 32), ("stride1", 1), ("k", k)],
    )
    return pick, records


@pytest.mark.parametrize(
    "arch, env, k, want",
    [
        ("gfx1250", None, 160, ops._TOPK),
        ("gfx1250", "0", 160, ops._TOPK),  # which aiter reads as on
        ("gfx1250", None, 161, ops._PICK),
        ("gfx950", None, 160, ops._TOPK),  # no FlyDSL decode gate takes k 160
        ("gfx942", None, 160, "its kernel on gfx942 is not known"),
        ("gfx1250", "1", 160, "gfx1250 under AITER_DISABLE_FLYDSL_TOPK_DECODE=1 is"),
    ],
)
def test_a_v41_prefill_pick_widened_to_its_k_runs_the_top_k_aiter_dispatches_there(
    monkeypatch, arch, env, k, want
):
    pick, records = _pick(monkeypatch, arch, k, env)
    visible = list(range(1025, 1281))  # past 1024 cached tokens: 160 blocks
    taken = _v41_index(monkeypatch, visible, [pick], prefill(256, 1), 1024)

    [record], ends = records, [-(-v // 8) for v in visible]
    assert record["op"] == ops._PICK  # the graph's
    if want not in (ops._TOPK, ops._PICK):
        assert not taken and want in record["refused"]
        return
    [call] = taken
    assert record.get("timed", ops._PICK) == want
    assert call["logits"].shape == (256, 160)
    bounds = ("row_starts", "row_ends") if want == ops._TOPK else ("seqLens",)
    assert [call[b].tolist() for b in bounds] == [ends] * len(bounds)


def _wrapped(kernel, rows, width, k=512, stable=True, bound=None):
    """A top-k of `rows` rows aiter's decode wrapper launched on `kernel` over
    logits `width` wide, each row's bound the staged one, the multi-CTA one's
    call stating `bound` as its `max_row_len`."""
    I32, plane = "torch.int32", ("logits", _t([rows, width], "activation"))
    ends = _t([rows], "metadata", dtype=I32)
    out = ("indices", _t([rows, k], "activation", dtype=I32))
    ints = [("stride0", width), ("stride1", 1), ("k", k), ("stable", stable)]
    if kernel == ops._PICK:
        scratch = ("workspace", _t([1], "activation", dtype="torch.uint8"))
        args = [("next_n", 1), ("seqLens", ends), out, ("numRows", rows)]
        return _leaf(kernel, plane, *args, *ints, scratch)
    if kernel == ops._MULTI:
        args = [("next_n", 1), ("seq_lens", ends), out, ("num_rows", rows)]
        ints += [("max_row_len", bound), ("row_starts", None)]
        return _leaf(kernel, plane, *args, *ints)
    args = [("row_starts", ends), ("row_ends", ends), out, ("values", None)]
    args += [("num_rows", rows), *ints, ("is_decode", True), ("next_n", 1)]
    return _leaf(kernel, plane, *args, ("packed_rows", False))


VISIBLE = list(range(1025, 1281))


def _widened_on_gfx950(monkeypatch, top_k):
    """`top_k`'s record and call at a prefill of 256 tokens past 1024 cached,
    which ranks 5 times the columns it traced, on gfx950; the call one its
    timed kernel takes."""
    _on_arch(monkeypatch, "gfx950")
    records = []
    monkeypatch.setattr(ops, "_journal", lambda path, got: records.extend(got) or got)
    [call] = _v41_index(monkeypatch, VISIBLE, [top_k], prefill(256, 1), 1024)
    [record] = records
    inspect.signature(ops._function(record.get("timed", top_k.name))).bind(**call)
    return record, call


@pytest.mark.parametrize(
    "kernel, rows, width, want",
    [
        (ops._MULTI, 128, 1632, ops._MULTI),  # 8160 columns, under the edge 8192
        (ops._MULTI, 128, 1640, ops._TOPK),  # 8200
        (ops._MULTI, 128, 4000, ops._TOPK),  # 20000, the edge before aiter#8877
        (ops._MULTI, 16, 6560, ops._MULTI),  # 32800 columns
        (ops._MULTI, 17, 6560, ops._TOPK),
        (ops._PICK, 128, 128, ops._MULTI),  # 640 columns, past k 512
        (ops._PICK, 256, 128, ops._TOPK),
        (ops._TOPK, 32, 20480, ops._MULTI),  # 102400 columns
        (ops._TOPK, 33, 20480, ops._TOPK),
    ],
)
def test_a_widened_gfx950_top_k_runs_the_kernel_aiter_s_gate_picks_by_width_and_rows(
    monkeypatch, kernel, rows, width, want
):
    # aiter's gfx950 rule gives a stable call of k 512 its single-launch
    # kernel to 8192 columns at 128 rows (20000 before ROCm/aiter#8877, which
    # sends 8193 to 20000 to the one-block kernel), 32768 to 65535 at 16,
    # 65536 to 131072 at 32
    record, call = _widened_on_gfx950(monkeypatch, _wrapped(kernel, rows, width))

    assert record.get("timed", kernel) == want
    assert call["logits"].shape == (rows, 5 * width)
    bounds = ("row_starts", "row_ends") if want == ops._TOPK else ("seq_lens",)
    assert [call[b].tolist() for b in bounds] == [VISIBLE[:rows]] * len(bounds)


@pytest.mark.parametrize("bound, want", [(65536, ops._MULTI), (None, ops._TOPK)])
def test_a_widened_gfx950_top_k_aiter_s_rule_runs_adaptively_stays_on_flydsl_s_entry(
    monkeypatch, bound, want
):
    # an unstable call of k 256 over 5000 columns at 16 rows: no single-launch
    # band of gfx950 takes k 256, but once the call bounds its rows, the
    # bound rounds up to the adaptive band of 8192 columns to 16 rows
    top_k = _wrapped(ops._MULTI, 16, 1000, k=256, stable=False, bound=bound)
    record, call = _widened_on_gfx950(monkeypatch, top_k)

    assert record.get("timed", ops._MULTI) == want
    assert call["logits"].shape == (16, 5000)
    bounds = ("row_starts", "row_ends") if want == ops._TOPK else ("seq_lens",)
    assert [call[b].tolist() for b in bounds] == [VISIBLE[:16]] * len(bounds)


def test_a_v41_prefill_pick_s_points_either_side_of_its_k_fit_one_family_by_context(
    monkeypatch,
):
    from compass.pricing.op.fit import ops as fit_ops

    pick, records = _pick(monkeypatch, "gfx1250", 128)
    # 64 and 96 index blocks on HIP's kernel, flat there; 160 and 288 on
    # FlyDSL's one-block, which moves with them
    for context in (256, 512, 1024, 2048):
        [call] = _v41_index(monkeypatch, [1] * 256, [pick], prefill(256, 1), context)
        width, one_block = call["logits"].shape[1], "row_starts" in call
        records[-1] |= {"kernels": ["one_block" if one_block else "hip"]}
        records[-1] |= {"cold_ns": 100.0 * width if one_block else 3000.0}

    [family] = fit_ops.fit(records)["families"].values()
    assert family["dims"] == ["T", "B", "context"]
    assert {k for _, _, (k,) in family["points"]} == {"hip", "one_block"}


def test_v41_index_leaves_rank_a_logits_plane_drawn_below_each_row_s_bound(
    monkeypatch,
):
    # ATOM's scorer writes the plane first, no leaf here: the page-wide
    # top-k, the pick's block maxima and a candidate list's top-k at decode B=2
    def top_k(width, bounds):
        bounds = [_t([2], bounds, dtype="torch.int32")] * 2
        return _leaf(
            ops._TOPK,
            ("logits", _t([2, width], "metadata")),
            *zip(("row_starts", "row_ends"), bounds),
            ("stride0", width),
        )

    maxima = _leaf(
        ops._MAXIMA,
        ("logits", _t([2, 64], "metadata")),
        ("visible", _t([2], "metadata", dtype="torch.int32")),
        ("maxima", _t([2, 8], "activation")),
        ("blocks", 8),
    )
    leaves = top_k(64, "metadata"), maxima, top_k(32, "activation")
    taken = _v41_index(monkeypatch, [50, 20], leaves, decode(2), 64)

    # rows seeing 50 and 20 compressed rows; the list keeps 26 and 20 of them
    for call, bounds in zip(taken, ([50, 20], [50, 20], [26, 20])):
        for row, n in zip(call["logits"], bounds):
            assert row[:n].ne(0).all() and row[n:].eq(0).all()


def test_a_v41_multi_cta_top_k_takes_its_bounds_and_ranks_a_plane_drawn_below_them(
    monkeypatch,
):
    # gfx950's multi-CTA top-k at decode B=2: the page-wide one, a candidate
    # list's and the pick's, on block maxima; no scorer or pick here
    def top_k(width, logits, bounds):
        return _leaf(
            ops._MULTI,
            ("logits", _t([2, width], logits)),
            ("seq_lens", _t([2], bounds, dtype="torch.int32")),
            ("stride0", width),
        )

    leaves = top_k(64, "metadata", "metadata"), top_k(32, "metadata", "activation")
    leaves += (top_k(8, "activation", "activation"),)
    taken = _v41_index(monkeypatch, [50, 20], leaves, decode(2), 64)

    # rows seeing 50 and 20 compressed rows; the list keeps 26 and 20 of
    # them, the pick ranks 7 and 3 blocks of 8
    ends = [[50, 20], [26, 20], [7, 3]]
    assert [call["seq_lens"].tolist() for call in taken] == ends
    for call, bounds in zip(taken, ends[:2]):
        for row, n in zip(call["logits"], bounds):
            assert row[:n].ne(0).all() and row[n:].eq(0).all()
    # a prefill of 256 past 1024 cached tokens ranks a plane as wide as its 40
    # KV blocks, not the 8 it traced; a candidate list's stays as it was sized
    leaves = top_k(8, "metadata", "metadata"), leaves[1]
    taken = _v41_index(monkeypatch, [50, 20], leaves, prefill(256, 1), 1024)
    assert [call["logits"].shape[1] for call in taken] == [40, 32]


def test_a_v41_fp4_packed_multi_cta_top_k_takes_its_starts_and_ranks_from_them(
    monkeypatch,
):
    # gfx950's multi-CTA top-k on V4.1's FP4 plane, its rows packed: a whole
    # context's on its scorer's logits, the pick's on its block maxima
    I32 = "torch.int32"
    staged, ends = _t([2], "metadata", dtype=I32), _t([2], "activation", dtype=I32)

    def top_k(width, bounds):  # each row the whole packed buffer
        return _leaf(
            ops._MULTI,
            *[("logits", _t([2, width], "metadata", [0, 1])), ("seq_lens", bounds)],
            *[("stride0", 0), ("row_starts", staged)],
        )

    records = []
    monkeypatch.setattr(ops, "_journal", lambda path, got: records.extend(got) or got)
    leaves = top_k(128, staged), top_k(16, ends)
    whole, pick = _v41_index(monkeypatch, [50, 20], leaves, decode(2), 64, fp4=True)

    # rows 64 columns and 8 blocks apart, a whole context's drawn from each start
    run = whole["logits"][0]
    assert whole["row_starts"].tolist() == [0, 64]
    assert run[:50].ne(0).all() and run[64:84].ne(0).all()
    assert run[50:64].eq(0).all() and run[84:].eq(0).all()
    assert pick["row_starts"].tolist() == [0, 8] and pick["seq_lens"].tolist() == [7, 3]
    assert records[1]["metadata"]["logits"] == "workspace._maxima"


def test_gfx950_s_v41_fp8_scorer_takes_its_bounds_tables_and_plane_as_gfx1250_s(
    monkeypatch,
):
    # gfx950's FP8 scorer, which ATOM calls as it calls gfx1250's: the
    # page-wide one and a candidate list's, at ratio 1
    I32 = "torch.int32"
    triton = "aiter.ops.triton.attention.pa_mqa_logits:deepgemm_fp8_paged_mqa_logits"

    def scorer(bounds, width):
        leaf = _leaf(
            triton,
            ("out_logits", _t([2, width], "metadata")),
            ("context_lens", _t([2], bounds, dtype=I32)),
            ("kv_indices", _t([2, width // 8], bounds, dtype=I32)),
            ("max_model_len", width),
        )
        return dataclasses.replace(leaf, stated=(("compress_ratio", 1),))

    records = []
    monkeypatch.setattr(ops, "_journal", lambda path, got: records.extend(got) or got)
    leaves = scorer("metadata", 64), scorer("activation", 32)
    page, listed = _v41_index(monkeypatch, [50, 20], leaves, decode(2), 64)

    # at decode B=2, rows seeing 50 and 20 compressed rows on their 8 tiles;
    # the list keeps 26 and 20 of them on 4
    named = records[0]["metadata"]
    assert named["context_lens"] == "step.visible.1"
    assert named["kv_indices"] == "workspace._tiles.1"
    assert page["context_lens"].tolist() == [50, 20]
    assert page["kv_indices"].tolist() == [
        [12, 13, 14, 15, 4, 5, 6, 7],
        [0, 1, 2, 3, 8, 9, 10, 11],
    ]
    assert listed["context_lens"].tolist() == [26, 20]
    assert listed["kv_indices"].tolist() == [[12, 14, 4, 6], [0, 1, 2, 0]]
    # a prefill of 32 past 32 cached tokens scores on a plane as wide as its 2
    # KV blocks, not the 1 it traced; a candidate list's stays as it was sized
    leaves = scorer("metadata", 32), leaves[1]
    page, listed = _v41_index(monkeypatch, [50, 20], leaves, prefill(32, 1), 32)
    assert [page["max_model_len"], listed["max_model_len"]] == [64, 32]
    assert [c["out_logits"].shape[1] for c in (page, listed)] == [64, 32]
    assert page["kv_indices"].shape == (2, 8)


def test_each_copy_of_a_v41_index_leaf_ranks_a_logits_plane_of_its_own():
    # V4.1's FP8 plane, which ATOM's preparation leaves as it was, at three
    # placements of decode B=2: they share one clone of it
    runner = _Runner()
    geometry = SimpleNamespace(layer_ratios=(1,), rows_per_page=lambda ratio: 32)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(2, 64)
    runner.forward_vars["ends"] = torch.tensor([50, 20])
    plane, ends = _t([2, 64], "metadata"), _t([2], "metadata", dtype="torch.int64")
    top_k = _leaf(ops._TOPK, ("logits", plane), ("row_ends", ends))
    maxima = _leaf(ops._MAXIMA, ("logits", plane), ("visible", ends))
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(top_k, maxima, layers=1)["region"])
    for p in range(3):
        stub._prepare((4 * p, 2 * p))

    # copy c at placement c, each drawn below each row's bound
    for sig, (op, instances) in stub.leaves.items():
        planes = [stub._copy(op, sig, instances, c)[0]["logits"] for c in range(3)]
        assert len({plane.data_ptr() for plane in planes}) == 3
        for plane in planes:
            assert plane[0, :50].ne(0).all() and plane[1, :20].ne(0).all()
            assert plane[0, 50:].eq(0).all() and plane[1, 20:].eq(0).all()


def test_each_copy_of_a_v41_index_scorer_writes_a_logits_plane_of_its_own():
    # V4.1's FP8 plane, which ATOM's preparation leaves as it was, at three
    # placements of decode B=2: they share one clone of it
    runner = _Runner()
    geometry = SimpleNamespace(layer_ratios=(1,), rows_per_page=lambda ratio: 32)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(2, 64)
    scorer = _leaf(ops._LOGITS, ("out_logits", _t([2, 64], "metadata")))
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(scorer, layers=1)["region"])
    for p in range(3):
        stub._prepare((4 * p, 2 * p))
    [(sig, (op, instances))] = stub.leaves.items()
    assert len({m[sig, "out_logits"][1].data_ptr() for _, m in stub.placed}) == 1

    # copy c at placement c
    planes = [stub._copy(op, sig, instances, c)[0]["out_logits"] for c in range(3)]
    assert len({plane.data_ptr() for plane in planes}) == 3


@pytest.mark.parametrize(
    "bounds, copies, buffers",
    [([100, 120, 110, 120], 11, 2), ([600] * 4, 3, 3), ([1000, 20, 20, 20], 5, 5)],
    ids=["rows_alike", "rows_past_half", "one_long_row"],
)
def test_a_v41_plane_counts_and_copies_the_columns_below_its_rows_bounds(
    bounds, copies, buffers
):
    # a top-k's FP8 plane, [4, 1024] float32, beside its 32-byte bounds, at
    # twice a cache of 20000 bytes: 8 copies of rows alike share a buffer,
    # 128 columns apart; rows past half its width take a buffer a copy, at
    # most four times that, and read past it
    runner = _Runner()
    geometry = SimpleNamespace(layer_ratios=(1,), rows_per_page=lambda ratio: 32)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(4, 1024)
    runner.forward_vars["ends"] = torch.tensor(bounds)
    plane, ends = _t([4, 1024], "metadata"), _t([4], "metadata", dtype="torch.int64")
    top_k = _leaf(ops._TOPK, ("logits", plane), ("row_ends", ends))
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(top_k, layers=1)["region"])
    stub._prepare((0, 0))
    [(sig, (op, instances))] = stub.leaves.items()

    n, size, _, _ = stub._plan(op, instances, {}, 4, 4, sig=sig, decode=True)
    planes = [stub._copy(op, sig, instances, c)[0]["logits"] for c in range(n)]

    assert (n, size) == (copies, 4 * sum(bounds) + 32)
    assert n * size > 20_000
    assert len({p.untyped_storage().data_ptr() for p in planes}) == buffers
    reach = list(enumerate(bounds))
    assert all(p[r, :b].ne(0).all() for p in planes for r, b in reach)
    for c, p in enumerate(planes):  # no copy reaches another's columns
        for r, b in reach:
            p[r, :b] = c
    assert all(p[r, :b].eq(c).all() for c, p in enumerate(planes) for r, b in reach)


@pytest.mark.parametrize(
    "llc, copies, buffers, starts",
    [(10_000, 14, 4, [0, 512, 1152, 1664]), (5_000, 6, 3, [0, 384])],
    ids=["stairs", "stairs_past_twice_cold"],
)
def test_a_v41_plane_s_copies_read_its_widest_row_beside_others_narrow_rows(
    llc, copies, buffers, starts
):
    # a top-k's FP8 plane, [4, 1024] float32, its first row reading 300
    # columns and the rest 20: a copy a row and 128 columns past another reads
    # its first row beside the other's second, two such stairs to a buffer 512
    # columns apart, and 14 copies read past twice the cache, where copies 384
    # columns apart, two to a buffer, read under it; at half the cache a
    # stair's buffer, 23040 bytes, would pass twice `COLD` times it
    bounds = [300, 20, 20, 20]
    runner = _Runner()
    geometry = SimpleNamespace(layer_ratios=(1,), rows_per_page=lambda ratio: 32)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(4, 1024)
    runner.forward_vars["ends"] = torch.tensor(bounds)
    plane, ends = _t([4, 1024], "metadata"), _t([4], "metadata", dtype="torch.int64")
    top_k = _leaf(ops._TOPK, ("logits", plane), ("row_ends", ends))
    stub = ops.Stub(runner, llc)
    stub.leaves = ops.leaves(_graph(top_k, layers=1)["region"])
    stub._prepare((0, 0))
    [(sig, (op, instances))] = stub.leaves.items()

    n, size, _, _ = stub._plan(op, instances, {}, 4, 4, sig=sig, decode=True)
    planes = [stub._copy(op, sig, instances, c)[0]["logits"] for c in range(n)]

    assert (n, size) == (copies, 4 * sum(bounds) + 32)
    assert (n * size > 2 * llc) == (llc == 10_000)
    assert len({p.untyped_storage().data_ptr() for p in planes}) == buffers
    reach = list(enumerate(bounds))
    for c, p in enumerate(planes):  # no copy reaches another's columns
        for r, b in reach:
            p[r, :b] = c
    assert all(p[r, :b].eq(c).all() for c, p in enumerate(planes) for r, b in reach)
    first = planes[0].untyped_storage().data_ptr()
    at = [p.storage_offset() for p in planes if p.untyped_storage().data_ptr() == first]
    assert at == starts


@pytest.mark.parametrize(
    "call_ns, calls",
    [(1.0, None), (ops.GRAPH_NS / 3.5, 3)],
    ids=["copies_under_calls", "a_copy_a_call"],
)
def test_a_v41_plane_whose_copies_read_under_twice_the_cache_refuses_by_name(
    monkeypatch, call_ns, calls
):
    # a top-k's FP8 plane, [8, 1024] float32, its first row reading 1000
    # columns and the rest 20: no stair fits beside its widest row, so its
    # copies stop at 3, where their buffers pass 4 * COLD times a cache of
    # 10000 bytes, at 4624 bytes a call: 13872 bytes, under the 5 copies
    # that pass twice the cache. Under 256 calls it refuses; where 3 calls
    # fill `GRAPH_NS`, each call reads a copy of its own, and it is timed.
    bounds = [1000] + [20] * 7
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    geometry = SimpleNamespace(layer_ratios=(1,), rows_per_page=lambda ratio: 32)
    runner.attn_metadata_builder = SimpleNamespace(geometry=geometry)
    runner.forward_vars["logits"] = torch.zeros(8, 1024)
    runner.forward_vars["ends"] = torch.tensor(bounds)
    plane, ends = _t([8, 1024], "metadata"), _t([8], "metadata", dtype="torch.int64")
    top_k = _leaf(ops._TOPK, ("logits", plane), ("row_ends", ends))
    found = ops.leaves(_graph(top_k, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    timed = []

    def replay(fn, cycle, flush=None):
        timed.append(len(cycle))
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], call_ns)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = ops.Stub(runner, 10_000).point(placed, decode(8), 20, found)

    if calls is None:
        assert record["refused"] == (
            "ValueError: its 3 copies for 256 calls read 69% of twice the cache: "
            "no cold layout fits its ragged rows"
        )
        assert timed == []
    else:
        assert "refused" not in record and timed == [calls]
        assert (record["copies"], record["calls"]) == (3, calls)
        assert record["footprint_bytes"] == 3 * (4 * sum(bounds) + 64)


def test_an_embedding_reads_the_token_ids_atom_prepared():
    runner = _Runner()
    # An index buffer whose name holds the slot's, which the name rule picks.
    runner.forward_vars["spec_state_indices"] = torch.zeros(8, dtype=torch.int32)
    stub = ops.Stub(runner, 10_000)
    embedding = _leaf(
        "aten.embedding.default",
        ("weight", _t([16, 3], "weight")),
        ("indices", _t([2], "metadata", dtype="torch.int32")),
    )
    stub.leaves = ops.leaves(_graph(embedding, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    assert [name for name, _ in views.values()] == ["input_ids"]


def test_a_v4_placement_s_csa_top_k_names_rows_of_its_own_blocks():
    # Decode rows at positions 1023, 511 and 15 see 256, 128 and 4 compressed
    # rows at ratio 4, 64 to a block: 4, 2 and 1 blocks. Each slice is the
    # top-k section, 8 ids or as many as the row sees, then a window of 4 the
    # builder wrote.
    class Csa(torch.nn.Module):
        # ATOM's CSA layer, whose package needs aiter's JIT to import: its fill
        # writes each token's top-k ids at the head of its slice as rows of
        # the blocks they fall in, as `csa_translate_pack` does
        indexer, compress_ratio = SimpleNamespace(index_topk=8), 4

        def _fill_csa_paged_compress(self, md, topk, positions, tokens):
            for t in range(tokens):
                start = int(md.kv_indptr_csa[t])
                k = int(md.kv_indptr_csa[t + 1]) - start - min(int(positions[t]) + 1, 4)
                ids = topk[t, :k].long()
                blocks = md.block_tables[md.batch_id_per_q_token[t], ids // 64]
                rows = blocks * md.envelope_rows + ids % 64
                md.kv_indices_csa[start : start + k] = rows

    i32 = functools.partial(torch.tensor, dtype=torch.int32)
    runner, envelope = _Runner(), 100
    runner.model.append(Csa())

    def prepare_model(batch):
        b = batch[0]
        tables = i32([[b, b + 1, b + 2, b + 3], [b + 4, b + 5, 0, 0], [b + 6, 0, 0, 0]])
        meta = fctx.AttentionMetaData(block_tables=tables, state=fctx.AttnState.DECODE)
        vars(meta).update(
            kv_indptr_csa=i32([0, 12, 24, 32]),
            kv_indices_csa=torch.full((32,), -1, dtype=torch.int32),
            batch_id_per_q_token=i32([0, 1, 2]),
            envelope_rows=envelope,
        )
        context = fctx.Context(positions=torch.tensor([1023, 511, 15]))
        fctx._forward_context = fctx.ForwardContext(attn_metadata=meta, context=context)
        return torch.zeros(3, dtype=torch.int32), None, None, None, True, False

    runner.prepare_model = prepare_model
    stub = ops.Stub(runner, 10_000)
    stub.leaves = {}

    for p in range(2):
        stub._prepare((8 * p, 0))

    sections = []
    for p, (snap, _) in enumerate(stub.placed):
        ids = snap.attn_metadata.kv_indices_csa.long()
        rows = [ids[:8], ids[12:20], ids[24:28]]
        assert (
            ids[8:12].eq(-1).all() and ids[20:24].eq(-1).all() and ids[28:].eq(-1).all()
        )
        for got, blocks in zip(rows[:2], ([0, 1, 2, 3], [4, 5])):
            assert set((got // envelope).tolist()) == {8 * p + b for b in blocks}
            assert (got % envelope < 64).all() and len(set(got.tolist())) == 8
        assert rows[2].tolist() == [(8 * p + 6) * envelope + i for i in range(4)]
        sections.append(ids)
    assert not torch.equal(*sections)


def test_a_v4_metadata_slot_is_a_view_of_the_buffer_atom_passes_or_refuses():
    # Each buffer ATOM passes is wider than one of its dtype `_meta`'s rules
    # take: one of the slot's own spec, or a tighter one its name also holds.
    # No HCA list is live, so an HCA layer's decode refuses past a decoy.
    nm, ps = "aiter.mla:mla_decode_fwd_v4_nm", "aiter.mla_decode_v4_ps_asm.default"
    asm = "aiter.mla_decode_v4_asm.default"
    sparse = "aiter.ops.triton.attention.pa_decode_sparse:pa_decode_sparse"
    prefill = "aiter.mla_sparse_prefill_fp8_asm.default"
    kernels = "aiter.ops.flydsl.kernels."
    csas = (
        f"{kernels}fused_compress_attn:flydsl_fused_compress_attn",
        f"{kernels}fused_compress_attn_gfx1250:flydsl_fused_compress_attn_gfx1250",
    )
    hcas = (
        f"{kernels}fused_compress_attn_hca:flydsl_hca_compress_attn",
        f"{kernels}fused_compress_attn_hca_gfx1250:flydsl_hca_compress_attn_gfx1250",
    )
    state = "atom.model_ops.v4_kernels.state_writes:update_compressor_states"
    qkn = "aiter._fused_qk_norm_rope_group_quant_kernel.default"
    bf16 = "atom.model_ops.v4_kernels.paged_decode:_sparse_attn_v4_paged_decode_triton"
    # Each decode's slots: the entries a leaf views and the buffer ATOM passes.
    indptr = {"kv_indptr": (5, "kv_indptr_{}")}
    bf16s = indptr | {"kv_indices": (6, "kv_indices_{}")}
    split = {"split_indptr": (5, "split_plan_{}.1")}
    lists = {
        "kv_indices_prefix": (6, "kv_indices_{}"),
        "kv_indptr_prefix": (5, "kv_indptr_{}"),
        "kv_indices_extend": (0, "kv_indices_{}"),
        "kv_indptr_extend": (5, "empty_kv_indptr"),
    }
    decodes = {
        **dict.fromkeys((nm, asm), indptr | split),
        ps: indptr,
        **dict.fromkeys((bf16, sparse), bf16s),
        prefill: lists,
    }

    def i32(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def meta(slot, *shape):
        return slot, _t(list(shape), "metadata", dtype="torch.int32")

    runner = _Runner()
    runner.forward_vars |= {
        "context_lens": i32(3),
        "top_ks": i32(4, 4),
        "v4_compress_plan_4": i32(8, 4),
        "v4_compress_plan_128": i32(8, 4),
        "v4_write_plan_4": i32(4, 4),
        "v4_write_plan_128": i32(8, 4),
    }
    v4 = {
        "qo_indptr": i32(5),
        "kv_indptr_swa": i32(5),
        "kv_indptr_csa": i32(9),
        "kv_indices_swa": i32(6),
        "kv_indices_csa": i32(12),
        "split_plan_swa": (5, i32(9)),
        "split_plan_csa": (5, i32(9)),
        "empty_kv_indptr": i32(9),
        "state_slot_in": i32(8),
        "state_slot_out": i32(8),
        "batch_id_per_q_token": i32(8),
    }
    prepare = runner.prepare_model

    def prepare_model(batch):
        prepared = prepare(batch)
        vars(fctx.get_forward_context().attn_metadata).update(v4)
        return prepared

    runner.prepare_model = prepare_model
    slots = meta("state_slot_mapping", 3)
    leaves = [
        dataclasses.replace(
            _leaf(name, *(meta(s, n) for s, (n, _) in passed.items())),
            stated=(("compress_ratio", r),),
        )
        for name, passed in decodes.items()
        for r in (0, 4, 128)
    ]
    leaves += [
        _leaf(name, ("ratio", r), slots, meta("plan_gpu", 4, 4))
        for r, names in ((4, csas), (128, hcas))
        for name in names
    ]
    leaves += [
        _leaf(state, ("ratio", 128), slots, meta("write_plan", 4, 4)),
        _leaf(qkn, meta("batch_id_per_token", 3)),
    ]
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(*leaves, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    got = {}
    for (s, path), (name, _) in views.items():
        op = stub.leaves[s][0]
        ratio = op.get("stated", op["args"]).get("compress_ratio")
        got.setdefault((op["op"], ratio), {})[path] = name

    def bound(slot, name):
        return f"ATOM passes {slot} {name}: not live" if "hca" in name else name

    assert got == {
        **{
            (name, r): {s: bound(s, b.format(kind)) for s, (_, b) in passed.items()}
            for name, passed in decodes.items()
            for r, kind in ((0, "swa"), (4, "csa"), (128, "hca"))
        },
        **{
            (name, None): {
                "state_slot_mapping": "state_slot_in",
                "plan_gpu": f"v4_compress_plan_{r}",
            }
            for r, names in ((4, csas), (128, hcas))
            for name in names
        },
        (state, None): {
            "state_slot_mapping": "state_slot_out",
            "write_plan": "v4_write_plan_128",
        },
        (qkn, None): {"batch_id_per_token": "batch_id_per_q_token"},
    }


def test_v4_index_writer_takes_atom_s_state_slots_and_dest_rows_by_ratio():
    # Bound by size, the state slots were `context_lens` and every destination
    # row `top_ks`. The dict's items are out of ratio order, so an item binds
    # by its key, not its place; no HCA buffer is live, so its item refuses.
    write = (
        "atom.model_ops.v4_kernels.paged_decode_indices:write_v4_paged_decode_indices"
    )
    rows = _t([8], "metadata", dtype="torch.int32")
    runner = _Runner()
    runner.forward_vars |= {
        "context_lens": torch.zeros(3, dtype=torch.int32),
        "top_ks": torch.zeros(8, dtype=torch.int32),
        "v4_meta_state_slot_out": torch.zeros(16, dtype=torch.int32),
        "v4_swa_dest_dense": torch.zeros(16, dtype=torch.int32),
        "v4_swa_dest_csa": torch.zeros(32, dtype=torch.int32),
    }
    leaf = _leaf(
        write,
        ("state_slot_per_seq", _t([3], "metadata", dtype="torch.int32")),
        ("dest_rows", Reduced("builtins:dict", ((128, rows), (0, rows), (4, rows)))),
    )
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(leaf, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    assert {p: n for (_, p), (n, _) in views.items()} == {
        "state_slot_per_seq": "v4_meta_state_slot_out",
        "dest_rows.0.1": "ATOM passes dest_rows.0.1 v4_swa_dest_hca: not live",
        "dest_rows.1.1": "v4_swa_dest_dense",
        "dest_rows.2.1": "v4_swa_dest_csa",
    }


def test_v4_qk_norm_takes_the_dest_rows_of_its_stated_ratio():
    # Bound by size, every ratio's destination rows were `top_ks`. No HCA
    # buffer is live, so the ratio-128 leaf refuses by that buffer's name.
    qkn = "aiter._fused_qk_norm_rope_group_quant_kernel.default"
    runner = _Runner()
    runner.forward_vars |= {
        "top_ks": torch.zeros(8, dtype=torch.int32),
        "v4_swa_dest_dense": torch.zeros(16, dtype=torch.int32),
        "v4_swa_dest_csa": torch.zeros(32, dtype=torch.int32),
    }
    rows = ("swa_dest_row", _t([8], "metadata", dtype="torch.int32"))
    leaves = [
        dataclasses.replace(_leaf(qkn, rows), stated=(("compress_ratio", r),))
        for r in (0, 4, 128)
    ]
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(*leaves, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    got = {
        stub.leaves[s][0]["stated"]["compress_ratio"]: n
        for (s, _), (n, _) in views.items()
    }
    assert got == {
        0: "v4_swa_dest_dense",
        4: "v4_swa_dest_csa",
        128: "ATOM passes swa_dest_row v4_swa_dest_hca: not live",
    }


def test_v4_bf16_qk_norm_takes_the_dest_rows_of_its_stated_ratio_and_atom_s_seq_ids():
    # The bf16 cache's leaf: bound by size, both slots were `top_ks`. No HCA
    # buffer is live, so the ratio-128 leaf's rows refuse by that buffer's name.
    qkn = "aiter.ops.flydsl.kernels.qk_norm_rope_quant:flydsl_qk_norm_rope_quant"
    runner = _Runner()
    runner.forward_vars |= {
        "top_ks": torch.zeros(8, dtype=torch.int32),
        "batch_id_per_q_token": torch.zeros(16, dtype=torch.int32),
        "v4_swa_dest_dense": torch.zeros(16, dtype=torch.int32),
        "v4_swa_dest_csa": torch.zeros(32, dtype=torch.int32),
    }
    row = _t([8], "metadata", dtype="torch.int32")
    slots = [("swa_dest_rows", row), ("batch_id_per_token", row)]
    leaves = [
        dataclasses.replace(_leaf(qkn, *slots), stated=(("compress_ratio", r),))
        for r in (0, 4, 128)
    ]
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(*leaves, layers=1)["region"])

    stub._prepare((0, 0))

    [(_, views)] = stub.placed
    got = {
        (stub.leaves[s][0]["stated"]["compress_ratio"], p): n
        for (s, p), (n, _) in views.items()
    }
    assert got == {
        (0, "swa_dest_rows"): "v4_swa_dest_dense",
        (4, "swa_dest_rows"): "v4_swa_dest_csa",
        (128, "swa_dest_rows"): "ATOM passes swa_dest_rows v4_swa_dest_hca: not live",
        **{(r, "batch_id_per_token"): "batch_id_per_q_token" for r in (0, 4, 128)},
    }


def test_v4_index_leaves_write_the_indptrs_atom_passes_and_a_decode_its_split_plan(
    monkeypatch,
):
    # The leaves of a placement share a metadata view's clone, and ATOM's
    # index builder writes its three indptrs. Bound by size, all three were
    # `cu_seqlens_q`, which the CSA decode then read as its split plan.
    indices = "atom.model_ops.v4_kernels.paged_decode_indices"
    build, write = (
        f"{indices}:build_v4_paged_decode_indptr",
        f"{indices}:write_v4_paged_decode_indices",
    )
    nm = "aiter.mla:mla_decode_fwd_v4_nm"
    cu = "atom.model_ops.decode_input_ids:fill_deferred_decode_ids"
    indptr = _t([3], "metadata", dtype="torch.int32")
    v4 = {
        "cu_seqlens_q": torch.arange(3, dtype=torch.int32),
        **{
            f"kv_indptr_{k}": torch.zeros(9, dtype=torch.int32)
            for k in ("swa", "csa", "hca")
        },
        # aiter's uniform plan of 5 splits a row, a row of ATOM's table
        "split_plan_csa": (
            5,
            (torch.arange(1, 17)[:, None] * torch.arange(9)).int()[4],
        ),
    }
    runner, read = _Runner(), {}
    prepare = runner.prepare_model

    def prepare_model(batch):
        prepared = prepare(batch)
        vars(fctx.get_forward_context().attn_metadata).update(v4)
        return prepared

    def written(swa_indptr, csa_indptr, hca_indptr):
        for t, per_row in ((swa_indptr, 2), (csa_indptr, 6), (hca_indptr, 3)):
            t.copy_(torch.arange(3) * per_row)

    calls = {
        build: written,
        write: lambda csa_indptr: read.update(write=csa_indptr.tolist()),
        nm: lambda kv_indptr, split_indptr: read.update(
            nm=kv_indptr.tolist(), split=split_indptr.tolist()
        ),
        cu: lambda cu: read.update(cu=cu.tolist()),
    }

    def time(self, op, sig, instances, n):
        calls[op["op"]](**self._copy(op, sig, instances, 0)[0])
        return {"cold_ns": 1.0}

    runner.prepare_model = prepare_model
    monkeypatch.setattr(ops.Stub, "_time", time)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    found = ops.leaves(
        _graph(
            _leaf(build, *((f"{k}_indptr", indptr) for k in ("swa", "csa", "hca"))),
            _leaf(write, ("csa_indptr", indptr)),
            dataclasses.replace(
                _leaf(nm, ("kv_indptr", indptr), ("split_indptr", indptr)),
                stated=(("compress_ratio", 4),),
            ),
            _leaf(cu, ("cu", indptr)),
            layers=1,
        )["region"]
    )
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    got = ops.Stub(runner, 5_000).point(placed, decode(2), 20, found)

    assert [r for r in got if "refused" in r] == []
    assert read == {
        "write": [0, 6, 12],
        "nm": [0, 6, 12],
        "split": [0, 5, 10],
        "cu": [0, 1, 2],
    }


@pytest.mark.parametrize(
    "attend",
    [
        "aiter.pa_sparse_prefill_fp8_opus.default",
        "aiter.mla_sparse_prefill_fp8_asm.default",
        "aiter.ops.triton.attention.pa_prefill_sparse:pa_prefill_sparse",
        "atom.model_ops.v4_kernels.paged_2src:_sparse_attn_v4_paged_2src_triton",
    ],
)
def test_v4_prefill_index_leaves_take_atom_s_lists_whole_by_ratio_past_cached_tokens(
    attend,
):
    # A prefill of 6 tokens over one row past 8 cached: each leaf's slots as the
    # capture, which caches none, sized them, and ATOM's step lists longer.
    # Bound by size, the writer's indptrs were `kv_indptr`, its batch ids
    # `top_ks`, its row scalars `context_lens`; a CSA layer's attention read the
    # HCA list, an HCA layer's the SWA one, both the indptr `kv_indptr`.
    fill = (
        "atom.model_ops.v4_kernels.paged_prefill_indices:write_v4_paged_prefill_indices"
    )

    def i32(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def meta(slot, *shape, dtype="torch.int32"):
        return slot, _t(list(shape), "metadata", dtype=dtype)

    runner = _Runner()
    runner.positions = torch.zeros(16, dtype=torch.int64)
    runner.forward_vars |= {"top_ks": i32(6), "context_lens": i32(1)}
    runner.forward_vars["kv_indptr"] = i32(7)
    lists = {"extend": 21, "prefix_swa": 9, "prefix_csa": 40, "prefix_hca": 15}
    v4 = {
        "cu_seqlens_q": torch.tensor([0, 6], dtype=torch.int32),
        "batch_id_per_q_token": i32(6),
        "state_slot_out": i32(1),
        "num_cached_tokens": torch.tensor([3], dtype=torch.int32),  # a past step's
        **{f"kv_indptr_{k}": i32(7) for k in lists},
        **{f"kv_indices_{k}": i32(n) for k, n in lists.items()},
    }
    prepare = runner.prepare_model

    def prepare_model(batch):
        prepared = prepare((0, 0))
        vars(fctx.get_forward_context().attn_metadata).update(v4)
        return prepared

    runner.prepare_model = prepare_model
    captured = {"extend": 21, "prefix_swa": 1, "prefix_csa": 12, "prefix_hca": 2}
    writer = _leaf(
        fill,
        meta("positions", 6, dtype="torch.int64"),
        meta("bid_per_token", 6),
        *(meta(s, 1) for s in ("chunk_start_per_seq", "cu_seqlens_q_per_seq")),
        meta("state_slot_per_seq", 1),
        meta("block_tables", 1, 8),
        *(meta(f"{k}_indptr", 7) for k in captured),
        *(meta(f"{k}_indices", n) for k, n in captured.items()),
    )
    attention = [
        dataclasses.replace(
            _leaf(
                attend,
                meta("kv_indices_prefix", n),
                meta("kv_indptr_prefix", 7),
                meta("kv_indices_extend", 21),
                meta("kv_indptr_extend", 7),
            ),
            stated=(("compress_ratio", r),),
        )
        for r, n in ((4, 12), (128, 2))
    ]
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(_graph(writer, *attention, layers=1)["region"])

    stub._prepare(SimpleNamespace(total_seqs_num_prefill=1, num_cached_tokens=[8]))

    [(_, views)] = stub.placed
    got = {}
    for (s, path), (name, view) in views.items():
        ratio = stub.leaves[s][0].get("stated", {}).get("compress_ratio")
        got[ratio, path] = name, view.numel()
    assert got == {
        (None, "positions"): ("positions", 6),
        (None, "bid_per_token"): ("batch_id_per_q_token", 6),
        (None, "chunk_start_per_seq"): ("num_cached_tokens", 1),
        (None, "cu_seqlens_q_per_seq"): ("cu_seqlens_q", 1),
        (None, "state_slot_per_seq"): ("state_slot_out", 1),
        (None, "block_tables"): ("block_tables", 8),
        **{(None, f"{k}_indptr"): (f"kv_indptr_{k}", 7) for k in lists},
        **{(None, f"{k}_indices"): (f"kv_indices_{k}", n) for k, n in lists.items()},
        **{
            (r, slot): (name, n)
            for r, kind in ((4, "csa"), (128, "hca"))
            for slot, name, n in (
                (
                    "kv_indices_prefix",
                    f"kv_indices_prefix_{kind}",
                    lists[f"prefix_{kind}"],
                ),
                ("kv_indptr_prefix", f"kv_indptr_prefix_{kind}", 7),
                ("kv_indices_extend", "kv_indices_extend", 21),
                ("kv_indptr_extend", "kv_indptr_extend", 7),
            )
        },
    }
    [start] = [v for (s, p), (_, v) in views.items() if p == "chunk_start_per_seq"]
    assert start.tolist() == [8]


def test_a_cached_v4_prefill_repeats_gathers_and_writes_on_what_atom_passes(
    monkeypatch,
):
    # A prefill of 1024 tokens over one row past 1024 cached. Bound by size,
    # the batch-id build repeated a TBO position, 4096, into the capture's 1024
    # tokens, the indexer's row starts gathered at another index list's rows,
    # and the window write's state slots were a count. The aten leaves run here,
    # as on the card. Beside no DeepSeek-V4 CSA layer, the gather keeps the
    # name rule and the write DeepSeek-V4.1's step slots.
    swa = "atom.model_ops.v4_kernels.state_writes:swa_write"
    build, gather = "aten.repeat_interleave.self_Tensor", "aten.index.Tensor"

    class Csa(torch.nn.Module):
        indexer, compress_ratio = SimpleNamespace(index_topk=8), 4

        def _fill_csa_paged_compress(self, *args):
            pass

    def i32(*values):
        return torch.tensor(values, dtype=torch.int32)

    def meta(slot, *shape, dtype="torch.int32"):
        return slot, _t(list(shape), "metadata", dtype=dtype)

    def prepare_model(batch):
        md = fctx.AttentionMetaData(cu_seqlens_q=i32(0, 1024), context_lens=i32(2048))
        vars(md).update(
            batch_id_per_q_token=torch.zeros(1024, dtype=torch.int32),
            kv_indices_prefix_swa=torch.full((1024,), 7, dtype=torch.int32),
            state_slot_out=i32(5, 0, 0, 0),
            step=SimpleNamespace(slots=i32(6, 0)),
        )
        context = fctx.Context(torch.arange(1024, 2048), scheduled_tokens_gpu=i32(1))
        fctx._forward_context = fctx.ForwardContext(attn_metadata=md, context=context)
        return torch.zeros(1024, dtype=torch.int32), None, None, None, True, False

    def call(stub, op, sig, instances, n):
        kwargs, _ = stub._copy(op, sig, instances, 0)
        if op["op"] == swa:
            return {}
        return {"out": len(ops._function(op["op"])(**kwargs))}

    monkeypatch.setattr(ops.Stub, "_time", call)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    rows = _t([1024], "metadata", dtype="torch.int32")
    found = ops.leaves(
        _graph(
            _leaf(
                build,
                meta("self", 1),
                meta("repeats", 1, dtype="torch.int64"),
                ("output_size", 1024),
            ),
            _leaf(gather, meta("self", 2), ("indices", (rows,))),
            _leaf(
                swa,
                meta("positions", 1024, dtype="torch.int64"),
                meta("cu_seqlens_q", 2),
                meta("state_slot_per_seq", 1),
            ),
            layers=1,
        )["region"]
    )
    batch = SimpleNamespace(total_seqs_num_prefill=1, num_cached_tokens=[1024])
    placed = SimpleNamespace(block_size=16, batch=lambda *a: batch)
    slots = {build: "repeats", gather: "indices.0", swa: "state_slot_per_seq"}
    got = {}
    for v4 in (True, False):
        runner = _Runner()
        runner.forward_vars["ub0_positions"] = torch.tensor([4096])
        runner.prepare_model = prepare_model
        if v4:
            runner.model.append(Csa())
        records = ops.Stub(runner, 10_000).point(placed, prefill(1024, 1), 1024, found)
        got[v4] = {
            r["op"]: (r["metadata"][slots[r["op"]]], r.get("out", "refused" in r))
            for r in records
        }

    assert got == {
        True: {
            build: ("context_lens.long", 2048),
            gather: ("batch_id_per_q_token", 1024),
            swa: ("state_slot_out", False),
        },
        False: {
            build: ("context_lens.long", 2048),
            gather: ("kv_indices_prefix_swa", True),
            swa: ("step.slots", False),
        },
    }


PREFILLS = [
    "aiter.pa_sparse_prefill_opus.default",
    "aiter.ops.triton.attention.pa_prefill_sparse:pa_prefill_sparse",
    "atom.model_ops.v4_kernels.paged_2src:_sparse_attn_v4_paged_2src_triton",
]
DECODES = [
    "aiter.ops.triton.attention.pa_decode_sparse:pa_decode_sparse",
    "atom.model_ops.v4_kernels.paged_decode:_sparse_attn_v4_paged_decode_triton",
]


@pytest.mark.parametrize("attend", PREFILLS)
def test_v4_bf16_prefill_attention_takes_v4_s_lists_by_ratio_and_v41_s_leaf_its_own(
    attend,
):
    # DeepSeek-V4's bf16-cache prefill attention is V4.1's sparse attention's
    # operator. On a V4 prefill past 8 cached tokens, bound by size, a CSA
    # layer's read the HCA list, an HCA layer's the SWA one, both the SWA
    # indptr, at the lists' captured spans. A V4.1 step holds none of V4's
    # lists, and its leaf takes V4.1's indptrs.
    cache = "attn_metadata_builder.cache.indptr_buffers"

    def i32(n):
        return torch.zeros(n, dtype=torch.int32)

    def meta(slot, n):
        return slot, _t([n], "metadata", dtype="torch.int32")

    lists = {"extend": 21, "prefix_swa": 9, "prefix_csa": 40, "prefix_hca": 15}
    v4 = {
        **{f"kv_indptr_{k}": i32(7) for k in lists},
        **{f"kv_indices_{k}": i32(n) for k, n in lists.items()},
    }

    def bound(step, held, stated):
        """Each slot's buffer and elements on a step whose attention metadata
        gains `step`, beside the runner's buffers `held`, by its leaf's ratio."""
        runner = _Runner()
        runner.forward_vars |= held
        prepare = runner.prepare_model

        def prepare_model(batch):
            prepared = prepare((0, 0))
            vars(fctx.get_forward_context().attn_metadata).update(step)
            return prepared

        runner.prepare_model = prepare_model
        attention = [
            dataclasses.replace(
                _leaf(
                    attend,
                    meta("kv_indices_prefix", n),
                    meta("kv_indptr_prefix", 7),
                    meta("kv_indices_extend", 21),
                    meta("kv_indptr_extend", 7),
                ),
                stated=stated(r),
            )
            for r, n in ((4, 12), (128, 2))
        ]
        stub = ops.Stub(runner, 10_000)
        stub.leaves = ops.leaves(_graph(*attention, layers=1)["region"])
        stub._prepare(SimpleNamespace(total_seqs_num_prefill=1, num_cached_tokens=[8]))
        [(_, views)] = stub.placed
        return {
            (stub.leaves[s][0]["stated"]["compress_ratio"], path): (
                name,
                None if view is None else view.numel(),  # None: refused
            )
            for (s, path), (name, view) in views.items()
        }

    assert bound(v4, {}, lambda r: (("compress_ratio", r),)) == {
        (r, slot): (name, n)
        for r, kind in ((4, "csa"), (128, "hca"))
        for slot, name, n in (
            ("kv_indices_prefix", f"kv_indices_prefix_{kind}", lists[f"prefix_{kind}"]),
            ("kv_indptr_prefix", f"kv_indptr_prefix_{kind}", 7),
            ("kv_indices_extend", "kv_indices_extend", 21),
            ("kv_indptr_extend", "kv_indptr_extend", 7),
        )
    }

    def geometry(r):
        return ("window_size", 128), ("compress_ratio", r), ("index_topk", None)

    v41 = {f"{cache}.{r}.{i}": i32(7) for r in (4, 128) for i in (0, 1)}
    got = bound({}, v41, geometry)
    # V4.1's index lists bind by size, at their captured spans
    assert {k: n for k, (_, n) in got.items()} == {
        (r, slot): n
        for r, captured in ((4, 12), (128, 2))
        for slot, n in (
            ("kv_indices_prefix", captured),
            ("kv_indptr_prefix", 7),
            ("kv_indices_extend", 21),
            ("kv_indptr_extend", 7),
        )
    }
    assert {k: name for k, (name, _) in got.items() if "indptr" in k[1]} == {
        (r, f"kv_indptr_{part}"): f"{cache}.{r}.{i}"
        for r in (4, 128)
        for i, part in enumerate(("prefix", "extend"))
    }


@pytest.mark.parametrize("prefills, decodes", zip(PREFILLS, DECODES + DECODES[:1]))
def test_v41_attention_takes_the_lists_atom_s_index_build_writes_for_its_pass(
    monkeypatch, prefills, decodes
):
    # V4.1's attention at ratio 2, its first layer there layer 2, over a
    # prefill's 4 rows and over its replay's query, whose row pointers ATOM
    # gathers at the query's rows (1, 0). ATOM's cache builds for the rows a
    # pass's batch ids keep lists `100 k` on, off a selection the bench
    # spreads over each row's visible rows, written on no step ATOM prepared.
    # A decode reads the rows its caller gathered, in turn, and ratio 2's
    # row pointers, not ratio 0's.
    from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    i32, built, fills, taken = torch.int32, [], [], {}

    def attention_indices(spec, step):
        built.append((spec.layer_id, step.selected[spec.topk_owner][0, 0].tolist()))
        fills.append((id(step), step.indptrs, step.indptr_buffers))
        n = int(step.batch_ids.ge(0).sum())
        return [torch.arange(n * k, dtype=i32) + 100 * k for k in (1, 2, 3, 4)]

    def call(stub, op, sig, instances, n):
        taken[op["args"]["q"]["shape"][0]] = stub._copy(op, sig, instances, 0)[0]
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    for layer, mode in ((2, AttentionMode.FULL), (3, AttentionMode.REUSE)):
        runner.model.append(torch.nn.Module())
        runner.model[-1].spec = LayerAttentionSpec(layer, 2, mode, 2, 2)
    visible = {2: torch.tensor([600, 600, 601, 601], dtype=i32)}
    step = BatchStep((), *(torch.zeros(4, dtype=i32),) * 4, None, visible=visible)
    step.indptrs, step.indptr_buffers = {2: "another pass's"}, {2: "its own"}
    step.decoder = SimpleNamespace(
        tail=step, tail_rows=torch.zeros(3), last=torch.zeros(1), filled_gpu=None,
        finishing_gpu=None, query_ids=torch.tensor([-1, -1, 0, -1], dtype=i32),
        query_ptrs=torch.tensor([1, 0], dtype=i32),
    )  # fmt: skip
    cache = SimpleNamespace(attention_indices=attention_indices)
    cache.indptrs = lambda step: None
    runner.kv_held = {
        f"{ops._CACHE.format(ratio=r)}.{i}": torch.full((9,), 10 * r + i, dtype=i32)
        for r in (0, 2)
        for i in (0, 1)
    }
    cache.geometry = SimpleNamespace(batch_topk=lambda ratio: 8)
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        vars(fctx._forward_context.attn_metadata).update(step=step, cache=cache)
        return out

    runner.prepare_model = prepare_model

    def attend(rows, *slots, kind=prefills, held=()):
        args = [(s, _t([n], "activation", dtype="torch.int32")) for s, n in slots]
        args += [(s, _t([n], "kv", dtype="torch.int32")) for s, n in held]
        q = "q", _t([rows, 2, 4], "activation")
        leaf = _leaf(kind, q, *args)
        return dataclasses.replace(leaf, stated=(("compress_ratio", 2),))

    prefix = "kv_indices_prefix"
    ptrs = ("kv_indptr_prefix", 5), ("kv_indptr_extend", 5)
    leaves = (
        attend(4, (prefix, 4), ("kv_indices_extend", 12), held=ptrs),
        attend(1, (prefix, 1), ("kv_indptr_prefix", 2)),
        attend(2, ("kv_indices", 6), kind=decodes, held=[("kv_indptr", 3)]),
    )
    found = ops.leaves(_graph(*leaves, layers=1)["region"])
    placed = SimpleNamespace(block_size=32, batch=lambda *a: a[1:])
    ops.Stub(runner, 10_000).point(placed, prefill(4, 1), 1196, found)

    assert taken[4]["kv_indices_prefix"].tolist() == [100, 101, 102, 103]
    assert taken[4]["kv_indices_extend"].tolist() == list(range(300, 312))
    assert taken[1]["kv_indices_prefix"].tolist() == [100]
    assert taken[1]["kv_indptr_prefix"].tolist() == [201, 200]
    assert [taken[4][s].tolist() for s, _ in ptrs] == [[20] * 5, [21] * 5]
    assert taken[2]["kv_indptr"].tolist() == [20] * 3
    assert taken[2]["kv_indices"].tolist() == list(range(6))
    # each build layer 2's, its rows' 8 ids spread from 0, the newest last
    assert {b[0] for b in built} == {2} and step.selected == {}
    assert built[0][1] == [0, 86, 172, 257, 343, 428, 514, 599]
    # one copy a pass, its indptrs filled afresh into the cache's buffers
    assert len({f[0] for f in fills}) == 2
    assert all(f[1:] == ({}, None) for f in fills)


def test_a_v41_attention_reads_the_pool_rows_its_pass_s_selection_names():
    # V4.1's attention at ratio 2, top-k 8, over a prefill's 4 rows of one
    # request from position 1199, seeing 600 and 601 rows, and over its
    # replay's query, the last. The bench spreads each row's 8 over its own
    # visible rows: the prefill's lists name 12 of the pool's rows of 16
    # bytes, the query's its 8.
    from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep, RequestSpan
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    i32, runner = torch.int32, _Runner()
    runner.config.kv_cache_block_size = 32
    runner.model.append(torch.nn.Module())
    runner.model[-1].spec = LayerAttentionSpec(2, 2, AttentionMode.FULL, 2, 2)
    visible = {2: torch.tensor([600, 600, 601, 601], dtype=i32)}
    spans = (RequestSpan(0, 1199, 0, 4, 0),)
    step = BatchStep(spans, *(torch.zeros(4, dtype=i32),) * 4, None, visible=visible)
    step.decoder = SimpleNamespace(
        tail=step, tail_rows=torch.zeros(3), last=torch.zeros(1), filled_gpu=None,
        finishing_gpu=None, query_ids=torch.tensor([-1, -1, -1, 0], dtype=i32),
        query_ptrs=torch.tensor([3, 0], dtype=i32),
    )  # fmt: skip
    lists = [torch.zeros(4, dtype=i32)] * 4
    cache = SimpleNamespace(attention_indices=lambda *_: lists)
    cache.geometry = SimpleNamespace(batch_topk=lambda ratio: 8)
    prepare = runner.prepare_model

    def prepare_model(batch):
        out = prepare(batch)
        vars(fctx._forward_context.attn_metadata).update(step=step, cache=cache)
        return out

    def attend(rows, *slots):
        args = [(s, _t([n], "activation", dtype="torch.int32")) for s, n in slots]
        q, kv = _t([rows, 2, 4], "activation"), _t([999, 4], "kv")
        leaf = _leaf(ops._ATTEND, ("q", q), ("unified_kv", kv), *args)
        top = ("window_size", 128), ("compress_ratio", 2), ("index_topk", 8)
        return dataclasses.replace(leaf, stated=top)

    runner.prepare_model, stub = prepare_model, ops.Stub(runner, 10_000)
    leaves = attend(4, ("kv_indices_prefix", 4))
    leaves = leaves, attend(1, ("kv_indices_prefix", 1), ("kv_indptr_prefix", 2))
    stub.leaves = ops.leaves(_graph(*leaves, layers=1)["region"])
    stub._prepare((0, 0))

    # by block, the prefill past the 8 a request its top-k reads at most
    assert {
        op["args"]["q"]["shape"][0]: stub._plan(op, i, {}, 99, 1, None, s)[3][0]
        for s, (op, i) in stub.leaves.items()
    } == {4: 12 * 16, 1: 8 * 16}


@pytest.mark.parametrize(
    "spans",
    [((1199, 4),), ((0, 3), (8190, 6)), ((1199, 4), (1199, 4)), ((9000, 300),)],
)
def test_the_host_s_spread_counts_the_rows_the_bench_s_candidates_keep(spans):
    # `_spread` off each request's (first position, rows), against the ids
    # `_candidates` keeps over the rows' visible rows, a request's apart: two
    # requests at the same rows name theirs twice
    ratio, k = 4, 16
    positions = torch.cat([torch.arange(p, p + n) for p, n in spans])
    ids = ops._candidates((positions + 1) // ratio, k).long()
    batch = torch.cat([torch.full((n,), i) for i, (_, n) in enumerate(spans)])
    kept = ids >= 0
    named = (batch[:, None].expand_as(ids)[kept] << 32 | ids[kept]).unique()
    assert ops._spread(spans, ratio, k) == named.numel()


def test_a_call_counts_its_module_s_tensors_and_cycles_over_every_layer():
    layers = {f"model.layers.{i}.attn": SimpleNamespace(layer_num=i) for i in (0, 1)}
    kv = {f"layer_{i}": SimpleNamespace(k_cache=torch.zeros(64, 16, 4)) for i in (0, 1)}
    stub = ops.Stub(_Runner(layers), 50)
    attn = {"op": "x", "args": {"layer": {"context": None}}}
    rope = {"op": "x", "args": {"rope": {"module": None}}}
    pairs = [{"layer": key} for key in layers]

    # 4 blocks of 256 bytes is past twice a 50-byte cache, and both layers still
    # cycle.
    assert stub._plan(attn, pairs, kv, 4, 2) == (2, 1024, 1, [0, 0])
    # A Linear(3, 3) holds 12 floats, 48 bytes: 3 copies pass twice 50, on one
    # placement.
    assert stub._plan(rope, [{"rope": "0"}], kv, 4, 2) == (3, 48, 1, [0, 0])


@pytest.mark.parametrize("tokens", [1, 16, 256])
def test_a_named_module_s_rope_tables_add_a_row_a_token_not_their_span(tokens):
    # Qwen's mrope leaf names its rotary module: cos and sin tables of 1000
    # positions, 32 bf16 a row, read at each token's position, beside a buffer
    # it reads whole.
    rope = torch.nn.Module()
    for name in ("cos_cache", "sin_cache"):
        rope.register_buffer(name, torch.zeros(1000, 1, 1, 32, dtype=torch.bfloat16))
    rope.register_buffer("other", torch.zeros(3))
    runner = _Runner()
    runner.model.append(rope)
    op = {"op": "x", "args": {"rotary_emb": {"module": None}}}

    _, size, _, _ = ops.Stub(runner, 50)._plan(
        op, [{"rotary_emb": "2"}], {}, 4, 2, tokens
    )

    # 64 bytes a token from each table and 12 of the other; by span, 128012.
    assert size == 2 * 64 * tokens + 12


def test_a_context_module_with_no_kv_layer_is_sized_by_its_own_tensors(monkeypatch):
    # DeepSeek-V4's Indexer: bound by its layer name, its pool on itself, no
    # layer_num and no entry in ATOM's KV registry.
    indexer = torch.nn.Module()
    indexer.register_buffer("kv_cache", torch.zeros(4, 16, 4))
    runner = _Runner({KEY.format(L=0): indexer})
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    q = ("q", _t([2, 4], "activation"))
    leaf = _leaf("aten.nowhere.default", q, ("layer", ir.ContextRef(KEY)), key=KEY)
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    stub = ops.Stub(runner, 5_000)

    [record] = stub.point(placed, decode(2), 20, found)

    # 32 bytes of q and 1024 of pool a call: 10 copies pass twice 5000, on one
    # placement.
    assert "refused" not in record
    assert (record["cold_ns"], record["footprint_bytes"]) == (1.0, 10 * 1056)
    assert record["placements"] == 1


def test_a_context_module_s_pool_view_is_sized_by_the_batch_s_blocks(monkeypatch):
    # DeepSeek-V4's Indexer as ATOM binds it: a view of the pool a block a row,
    # FP4 data and scales, beside tensors of its own, one 0-dim; no layer_num.
    def indexer():
        module = torch.nn.Module()
        module.register_buffer("kv_cache", torch.zeros(64, 16, 4))
        module.register_buffer("own", torch.zeros(3))
        module.register_buffer("scale", torch.zeros(()))
        module.kv_scale = torch.zeros(64, 16)
        return module

    runner = _Runner({KEY.format(L=i): indexer() for i in (0, 1)})
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    q = ("q", _t([2, 4], "activation"))
    leaf = _leaf("aiter.indexer", q, ("layer", ir.ContextRef(KEY)), key=KEY)
    found = ops.leaves(_graph(leaf, layers=2)["region"])

    [record] = ops.Stub(runner, 5_000).point(placed, decode(2), 20, found)

    # Two rows of 20 tokens read 4 of the pool's 64 blocks, 320 bytes each,
    # beside 32 of q and 16 of its own: 1328 a call, 8 copies past twice 5000,
    # cycling the two layers over 4 placements of the batch.
    assert record["footprint_bytes"] == 8 * 1328
    assert record["placements"] == 4
    assert runner.batches == [(4 * p, 2 * p) for p in range(4)]


def test_a_kv_argument_is_a_view_of_the_runner_s_kv_and_its_copies_cycle_placements(
    monkeypatch,
):
    # DeepSeek-V4: the pools are runner attributes, each layer's view of the
    # plane from its base row to the end, the state slots a strided view; the
    # capture's pool was sized otherwise.
    plane, state = torch.zeros(100, 4), torch.zeros(6, 2, 4)
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 6})
    runner.kv_held = {
        "v4_unified_kv": [plane, plane[2:]],
        "v4_state": state,
        "num_kv_heads": 1,
    }
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    kv = ("kv", _t([60, 1, 1, 4], "kv", stride=[4, 4, 4, 1]))
    found = ops.leaves(
        _graph(
            _leaf(
                "x", ("q", _t([2, 4], "activation")), kv, ("st", _t([5, 2, 4], "kv"))
            ),
            _leaf("y", ("kv", _t([500, 4], "kv"))),
            layers=1,
        )["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        got = {
            r["op"]: r
            for r in ops.Stub(runner, 1000).point(placed, decode(2), 20, found)
        }

    # 32 bytes of q, and per state slot of the two rows 16 of kv and 32 of
    # state: 128 a call, 16 copies past twice 1000 bytes, each its own
    # placement, which the pool's 64 blocks hold; 6 slots hold 3 of two rows,
    # and the placements past them take those slots again.
    record = got["x"]
    assert record["metadata"] == {"kv": "v4_unified_kv.1", "st": "v4_state"}
    assert (record["copies"], record["placements"]) == (16, 16)
    assert runner.batches == [(4 * p, 2 * p % 6) for p in range(16)]
    for c, (kwargs, snap) in enumerate(graphs[0][:16]):
        assert kwargs["kv"].untyped_storage().data_ptr() == plane.data_ptr()
        assert kwargs["kv"].storage_offset() == 8
        assert kwargs["kv"].shape == (60, 1, 1, 4)
        assert kwargs["st"].data_ptr() == state.data_ptr()
        assert set(snap.attn_metadata.block_tables.flatten().tolist()) == {4 * c}
    assert "ATOM's live KV has no room for kv [500, 4]" in got["y"]["refused"]


def test_a_compressor_state_is_a_layer_of_its_own_field_and_every_slot_stays_in_it():
    # DeepSeek-V4's compressor state: a field per compressor kind, each a
    # `[layers, slots, rows, dim]` view strided by its plane's slot. The HCA
    # state sits in the wide plane, the CSA indexer's in the narrow one after
    # it, the tighter; the capture's pool held fewer slots.
    from atom.model_ops.attentions.pool_layout.entry_arena import (
        EntryField,
        EntryMajorArena,
    )

    slots, f32 = 8, torch.float32
    pool = torch.zeros(slots * (4096 + 1024), dtype=torch.uint8)
    wide, narrow = pool[: slots * 4096], pool[slots * 4096 :]
    hca = EntryMajorArena(
        [EntryField("hca", 2, (4, 8), f32)], slots, "cpu", wide, slot_stride=4096
    )
    idx = EntryMajorArena(
        [EntryField("idx", 2, (2, 4), f32)], slots, "cpu", narrow, slot_stride=1024
    )
    runner = SimpleNamespace(
        kv_held={
            "v4_hca_main_kv_state": hca.view("hca"),
            "v4_csa_idx_kv_state": idx.view("idx"),
        }
    )
    spec = {"shape": [2, 4, 8], "stride": [1024, 8, 1], "dtype": F32, "role": "kv"}

    name, view = ops._kv(spec, "kv_state", ops._held(runner, {}))

    # the end of the last slot ATOM hands out, at the view's slot stride
    last = view.storage_offset() + (slots - 1) * view.stride(0) + 4 * 8
    assert last <= pool.numel() // f32.itemsize
    assert name == "v4_hca_main_kv_state.1"
    assert view.storage_offset() == hca.view("hca")[1].storage_offset()


def test_a_v4_compressor_s_kv_cache_is_its_layer_s_block_view_and_no_other():
    # DeepSeek-V4's main compressors write their layer's rows of every block
    # of the plane, a view strided by a block's rows of every layer that no
    # runner attribute holds: 4 a block in a CSA layer, 2 in an HCA one. A
    # layer's view of the plane from its base row to the end is the tighter.
    plane = torch.zeros(8 * 10, 4)
    blocks = plane.view(8, 10, 4)

    def layer(base, rows):
        compressor = torch.nn.Module()
        compressor.kv_cache, compressor.kv_cache_rope = (
            blocks[:, base : base + rows],
            None,
        )
        return torch.nn.ModuleDict(
            {"attn": torch.nn.ModuleDict({"compressor": compressor})}
        )

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer(0, 4), layer(4, 2), layer(6, 4)])
    runner = SimpleNamespace(
        model=model, kv_held={"v4_unified_kv": [plane, plane[30:]]}
    )
    held = ops._held(runner, {})

    def bound(rows):
        spec = {"shape": [6, rows, 4], "stride": [40, 4, 1], "dtype": F32, "role": "kv"}
        return ops._kv(spec, "kv_cache", held)

    (hca, hca_view), (csa, csa_view), (other, none) = bound(2), bound(4), bound(3)
    assert (hca, hca_view.storage_offset()) == ("layers.1.attn.compressor.kv_cache", 16)
    assert (csa, csa_view.storage_offset()) == ("layers.2.attn.compressor.kv_cache", 24)
    assert none is None
    assert other.startswith("ATOM's KV holds no tensor laid out as kv_cache [6, 3, 4]")


@pytest.mark.parametrize("faulted", [False, True])
def test_a_rank_whose_device_faulted_dies_and_one_that_refused_measures_on(
    monkeypatch, tmp_path, faulted
):
    # A HIP fault is sticky: a rank that refused the leaf and went on would
    # hold its peers in their next collective until that timed out. One that
    # journaled the leaf first would have the next leaf refused in its place.
    def synchronize(device):
        if faulted:
            raise RuntimeError("HIP error: an illegal memory access was encountered")

    exits, journal = [], tmp_path / "points.jsonl"
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(
        ops.os, "_exit", lambda code: exits.append((code, journal.exists()))
    )
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: 1 / 0)
    runner = _Runner()
    runner.device = torch.device("cuda", 0)
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    found = ops.leaves(
        _graph(_leaf("x", ("q", _t([2, 4], "activation"))), layers=1)["region"]
    )

    [record] = ops.Stub(runner, 5_000, journal).point(placed, decode(2), 20, found)

    assert record["refused"] == "ZeroDivisionError: division by zero"
    # the journal holds no record of the leaf when the rank ends
    assert exits == ([(1, False)] if faulted else [])


def test_a_plane_argument_is_sized_by_the_rows_of_the_batch_s_blocks(monkeypatch):
    # DeepSeek-V4's decode attention states its layer's window and compress
    # ratio and reads a plane indexed by rows, beside a model's state slots;
    # a leaf stating the ratio alone writes a row per state slot; one stating
    # an indexer's top-k reads at most that many rows a request.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 7})
    runner.config.kv_cache_block_size = 16
    runner.kv_held = {"v4_unified_kv": [torch.zeros(100, 4)]}
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    leaf = _leaf(
        "aiter.decode", ("q", _t([2, 4], "activation")), ("kv", _t([60, 4], "kv"))
    )
    found = ops.leaves(
        _graph(
            dataclasses.replace(
                leaf, stated=(("window_size", 8), ("compress_ratio", 4))
            ),
            dataclasses.replace(
                leaf, name="aiter.write", stated=(("compress_ratio", 4),)
            ),
            dataclasses.replace(
                leaf,
                name="aiter.sparse",
                stated=(("window_size", 8), ("compress_ratio", 4), ("index_topk", 3)),
            ),
            dataclasses.replace(
                leaf,
                name="aiter.top1",
                stated=(("window_size", 8), ("compress_ratio", 4), ("index_topk", 1)),
            ),
            layers=1,
        )["region"]
    )
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    got = {
        r["op"]: r for r in ops.Stub(runner, 1000).point(placed, decode(2), 20, found)
    }

    # Two rows of 20 tokens hold 4 blocks of 16, 16 rows at ratio 4: 256 bytes
    # of kv and 32 of q a call, 7 copies past twice 1000 bytes. A block a
    # request, 32 of kv: 32 copies on the 16 placements the pool holds, a
    # block view read once at each, whatever the 7 slots hold.
    # Past 4 x 3 tokens a request reads 3 of its 5 rows: 96 bytes of kv, 16
    # copies. At top-k 1, 32 of kv: 32 copies on the 16 placements, each read
    # once.
    assert got["aiter.decode"]["footprint_bytes"] == 7 * 288
    assert got["aiter.write"]["footprint_bytes"] == 32 * 32 + 16 * 32
    assert got["aiter.sparse"]["footprint_bytes"] == 16 * 128
    assert got["aiter.top1"]["footprint_bytes"] == 32 * 32 + 16 * 32
    assert got["aiter.decode"]["placements"] == 16
    assert runner.batches == [(4 * p, 2 * p % 6) for p in range(16)]


@pytest.mark.parametrize(
    "entries, footprint", [({"state": 7}, 21 * 32 + 3 * 64), ({}, 13 * 160)]
)
def test_a_strided_kv_argument_is_sized_by_its_entry_s_span(
    monkeypatch, entries, footprint
):
    # DeepSeek-V4's compressor views: an entry of 2 rows of 4 floats, strided
    # by 16 rows, as a state slot is by the whole slot and a block by every
    # layer's rows.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries=entries)
    runner.kv_held = _state((2, 4))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    kv = ("kv", _t([8, 2, 4], "kv", stride=[64, 4, 1]))
    leaf = _leaf("aiter.compress", ("q", _t([2, 4], "activation")), kv)
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    [record] = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    # 32 bytes of q and 32 of kv an entry: per state slot of the two rows 96 a
    # call, 21 copies past twice 1000 bytes on 16 placements, whose kv is the
    # 3 slot pairs 7 slots hold, read once; with no state, per block of the 4
    # the rows hold, 160 a call and 13 copies.
    assert record["footprint_bytes"] == footprint


@pytest.mark.parametrize(
    "layers, timed, footprint",
    [(1, {}, 7 * 32 + 4 * 256), (2, {"copies": 3}, 3 * 32 + 2 * 256)],
)
def test_a_state_only_leaf_counts_each_slot_its_copies_read_once(
    monkeypatch, layers, timed, footprint
):
    # DeepSeek-V4's update_compressor_states reads its batch's state slots
    # alone: placements past the slots take them again, and a layer's copy at
    # a placement reads the slots another layer's copy there does.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 8})
    runner.kv_held = _state((16,))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0, **timed})
    state = _t([8, 16], "kv", stride=[64, 1])
    args = ("kv", _t([2, 4], "activation")), ("kv_state", state), ("score", state)
    leaf = _leaf("v4.states", *args, ("layer", ir.ContextRef(KEY)), key=KEY)
    found = ops.leaves(_graph(leaf, layers=layers)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    [record] = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    # 32 bytes of kv and two states of 128 a call: 7 copies pass twice 1000.
    # One layer's take 7 placements on 4 slot pairs; two layers' 3 timed
    # copies take 2 of their 4 placements.
    assert record["footprint_bytes"] == footprint
    assert {slot for _, slot in runner.batches} == {0, 2, 4, 6}


def test_a_kv_leaf_past_its_cold_copies_counts_each_copy_s_activations_once(
    monkeypatch,
):
    # update_compressor_states in 10 layers: 32 bytes of kv and two states of
    # 128 a call, 7 copies past twice 1000. The 10 layers take 10 copies on one
    # placement, and copies 7 to 9 read copies 0 to 2's kv.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 8})
    runner.kv_held = _state((16,))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    state = _t([8, 16], "kv", stride=[64, 1])
    args = ("kv", _t([2, 4], "activation")), ("kv_state", state), ("score", state)
    leaf = _leaf("v4.states", *args, ("layer", ir.ContextRef(KEY)), key=KEY)
    found = ops.leaves(_graph(leaf, layers=10)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    kvs = [kwargs["kv"] for kwargs, _ in graphs[0][:10]]
    assert len({id(kv) for kv in kvs}) == 7
    assert all(kv is kvs[c % 7] for c, kv in enumerate(kvs))
    assert (record["copies"], record["placements"]) == (10, 1)
    assert record["footprint_bytes"] == 7 * 32 + 256


def test_a_block_view_beside_state_slots_counts_once_a_placement(monkeypatch):
    # DeepSeek-V4's decode compressor: it writes its row to a view of the
    # plane's blocks and reads its state, beside 6 state slots. A placement
    # puts the batch on blocks of its own, and on slots past the 3 pairs the
    # slots hold only the first pairs again.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 6})
    runner.kv_held = {"v4_unified_kv": [torch.zeros(100, 4)], **_state((16,), 6)}
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    kv, st = _t([60, 4], "kv"), _t([6, 16], "kv", stride=[64, 1])
    leaf = _leaf("v4.compress", ("q", _t([2, 4], "activation")), ("kv", kv), ("st", st))
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    [record] = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    # 32 bytes of q, 32 of kv and 128 of state a call: 11 copies pass twice
    # 1000, each its own placement. The kv counts at all 11, the state at 3.
    assert record["metadata"] == {"kv": "v4_unified_kv.0", "st": "v4_state.0"}
    assert record["placements"] == 11
    assert record["footprint_bytes"] == 11 * 32 + 11 * 32 + 3 * 128


def test_a_one_layer_field_filling_its_entry_counts_each_row_s_slot(monkeypatch):
    # A state field of one layer of 64 floats, its whole 256-byte entry, taken
    # whole: `[1, 8, 64]` strided `[64, 64, 1]`, its layer strided as its slot.
    runner = _Runner()
    runner.pool_plan = SimpleNamespace(entries={"state": 8})
    runner.kv_held = _state((64,))
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    field = _t([1, 8, 64], "kv", stride=[64, 64, 1])
    leaf = _leaf("v4.select", ("q", _t([2, 4], "activation")), ("st", field))
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    [record] = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    # 32 bytes of q and two rows' slots of 256 a call: 4 copies pass twice
    # 1000, on the 4 slot pairs 8 slots hold
    assert record["metadata"] == {"st": "v4_state"}
    assert record["footprint_bytes"] == 4 * 32 + 4 * 512


@pytest.mark.parametrize(
    "shape, footprint", [(decode(2), 7 * 288), (prefill(6, 2), 3 * 800)]
)
def test_a_rope_table_adds_a_row_a_token_not_its_span(monkeypatch, shape, footprint):
    # DeepSeek-V4's compressor: cos and sin tables of 1000 positions, a row
    # of 32 bf16 at each, read one row at a token's position.
    runner = _Runner()
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    table = _t([1000, 1, 1, 32], "weight", [32, 32, 32, 1], "torch.bfloat16")
    q = ("q", _t([2, 4], "activation"))
    leaf = _leaf("aiter.compress", q, ("cos_cache", table), ("sin_cache", table))
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    [record] = ops.Stub(runner, 1000).point(placed, shape, 20, found)

    # 32 bytes of q and 64 a token from each table: 2 decode tokens make 288 a
    # call, 7 copies past twice 1000 bytes; 6 prefill tokens 800 and 3 copies.
    # By span, the tables' 128000 bytes would make one copy.
    assert record["footprint_bytes"] == footprint


@pytest.mark.parametrize("positions, rows", [(None, 12), (10, 10)])
def test_a_rope_table_under_a_drafter_adds_a_row_a_position_or_token(
    monkeypatch, positions, rows
):
    # Two decode rows under 5 drafts verify 12 tokens: cos and sin, 64 bytes a
    # row, read a row at each position the call takes (a drafter's own 10),
    # else a row a token, not a row a request.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    table = _t([1000, 32], "weight", dtype="torch.bfloat16")
    at = [("positions", _t([positions or 1], "metadata", dtype="torch.int64"))]
    args = [("cos", table), ("sin", table), *at[: bool(positions)]]
    found = ops.leaves(_graph(_leaf("aiter.rope", *args), layers=1)["region"])
    drafting = SimpleNamespace(block_size=16, drafts=5, batch=lambda v, b, s: (b, s))

    [record] = ops.Stub(_Runner(), 1).point(drafting, decode(2), 20, found)

    assert record["footprint_bytes"] == 128 * rows + 8 * (positions or 0)


@pytest.mark.parametrize(
    "name, bound, size",
    [
        ("aiter.attend", "attn_metadata_builder.cache.indptr_buffers.1.0", 97 * 4 + 8),
        ("aten.slice.Tensor", "attn_metadata_builder.cache.pool", 0),
        ("aten.reshape.default", "attn_metadata_builder.cache.pool", 4 * 4 + 8),
        ("aiter.attend", "attn_metadata_builder.cache.pool", 4 * 4 + 8),
    ],
)
def test_a_v41_pointer_table_counts_its_entries_and_a_view_none(name, bound, size):
    # DeepSeek-V4.1's KV-bound pointer table, 97 entries for 96 tokens, is read
    # whole, not a row a block; a view reads none of its KV tensor or its 8
    # bytes of activation, but a reshape, which may copy, reads as any other
    # leaf: a row a block, of the batch's 4.
    stub = ops.Stub(_Runner(), 1000)
    stub.kv["leaf", "kv"] = bound, None
    kv = {"shape": [97], "stride": [1], "dtype": "torch.int32", "role": "kv"}
    x = {"shape": [2], "stride": [1], "dtype": "torch.int32", "role": "activation"}
    op = {"op": name, "args": {"kv": kv, "x": x}}

    assert stub._plan(op, [{}], {}, 4, 2, 96, "leaf", True)[1] == size


def test_a_v41_attention_reads_its_pass_s_indptrs_whatever_was_timed_before_it(
    monkeypatch,
):
    # V4.1's attention at ratio 1 over a prefill's 4 rows and over its replay
    # tail's 2, the first a padding row, each reading the cache's indptrs as
    # KV. A scan timed first writes -7 there, as another pass's scan would;
    # each attention reads the selection of 2 a row ATOM's first reader of
    # its pass fills. A cache that fills none refuses the leaf by name.
    from atom.model_ops.attentions.deepseek_v41.metadata import BatchStep

    i32, cache = torch.int32, ops._CACHE.format(ratio=1)

    class Cache:
        """`PagedAttentionCache.indptrs`' fill: into a step's own buffers, or
        these, which ATOM's allocation bound."""

        def __init__(self):
            pair = torch.zeros(9, dtype=i32), torch.zeros(9, dtype=i32)
            self.indptr_buffers = {1: pair}

        def indptrs(self, step):
            for p, _ in (step.indptr_buffers or self.indptr_buffers).values():
                p[0], p[1 : step.running_tokens + 1] = (
                    0,
                    (step.batch_ids >= 0).cumsum(0) * 2,
                )

    taken, held = {}, {"cache": Cache()}

    def call(stub, op, sig, instances, n):
        kwargs = stub._copy(op, sig, instances, 0)[0]
        if op["op"] == ops._SCAN:
            kwargs["pptrs"][0].fill_(-7)
        else:
            taken[op["args"]["q"]["shape"][0]] = kwargs["kv_indptr_prefix"].tolist()
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    pair = held["cache"].indptr_buffers[1]
    runner.kv_held = {f"{cache}.{i}": t for i, t in enumerate(pair)}

    def step(*ids):
        ids = torch.tensor(ids, dtype=i32)
        return BatchStep((), *(torch.zeros_like(ids),) * 3, ids, None)

    main, tail = step(0, 1, 2, 3), step(-1, 0)
    main.decoder = SimpleNamespace(
        tail=tail, tail_rows=torch.zeros(2), last=torch.zeros(1),
        query_ids=tail.batch_ids, filled_gpu=None, finishing_gpu=None,
    )  # fmt: skip
    prepare = runner.prepare_model

    def prepare_model(batch):  # and the step V4.1's builder prepares
        out = prepare(batch)
        vars(fctx._forward_context.attn_metadata).update(step=main, **held)
        return out

    runner.prepare_model = prepare_model

    def kv(n):
        return _t([n], "kv", dtype="torch.int32")

    def attend(rows):
        ptrs = [(f"kv_indptr_{s}", kv(rows + 1)) for s in ("prefix", "extend")]
        q = "q", _t([rows, 2], "activation")
        leaf = _leaf("aiter.pa_sparse_prefill_opus.default", q, *ptrs)
        return dataclasses.replace(leaf, stated=(("compress_ratio", 1),))

    scan = _leaf(ops._SCAN, ("pptrs", (kv(5),)), ("eptrs", (kv(5),)), ("ratios", (1,)))
    found = ops.leaves(_graph(scan, attend(4), attend(2), layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda *a: a[1:])
    got = ops.Stub(runner, 1).point(placed, prefill(4, 1), None, found)

    assert taken == {4: [0, 2, 4, 6, 8], 2: [0, 0, 2]}
    assert {r["metadata"]["kv_indptr_prefix"] for r in got[1:]} == {f"{cache}.0"}

    held["cache"] = SimpleNamespace()
    got = ops.Stub(runner, 1).point(placed, prefill(4, 1), None, found)

    why = f"no pass here fills kv_indptr_prefix {cache}.0"
    assert [r.get("refused") for r in got] == [None] + [f"ValueError: {why}"] * 2


@pytest.mark.parametrize(
    "name, table, ids, role, n, copies, footprint",
    [
        ("aten.embedding.default", "weight", "indices", "metadata", 2, 51, 51 * 40),
        (
            "atom.model_ops.triton_hash_topk:hash_topk_triton",
            "tid2eid",
            "ids",
            "activation",
            16,
            7,
            7 * 320,
        ),
    ],
)
def test_a_gathered_table_s_copies_read_disjoint_rows_of_one_table(
    monkeypatch, name, table, ids, role, n, copies, footprint
):
    # A 1000-row table of 16 bytes a row, read at a decode of 2 rows: the
    # embedding by its 2 token ids, 32 bytes of rows and 8 of ids a call, 51
    # copies past twice 1000 bytes; the hash router by 8 ids a row, 256 and
    # 64, 7 copies. By span, the table's 16000 bytes made one copy, every call
    # the same rows. The leaf occurs 64 times, more than its copies: the table
    # stays one weight, not one an occurrence.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    leaf = _leaf(
        name,
        (table, _t([1000, 4], "weight")),
        (ids, _t([n], role, dtype="torch.int32")),
    )
    found = ops.leaves(_graph(leaf, layers=64)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append([kwargs for kwargs, _ in calls])
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = ops.Stub(_Runner(), 1000).point(placed, decode(2), 20, found)

    assert record.get("refused") is None
    cold = graphs[0]
    read = torch.cat([c[ids] for c in cold[:copies]])
    assert (record["copies"], record["footprint_bytes"]) == (copies, footprint)
    assert len({id(c[table]) for c in cold}) == 1
    assert read.unique().numel() == copies * n
    assert 0 <= read.min() <= read.max() < 1000


def test_a_slot_named_as_a_v4_hca_workspace_field_is_a_view_of_that_field(
    monkeypatch,
):
    # aiter's workspace is a NamedTuple, one per device: this runner's is at
    # index 1, another's at 0. A live buffer of o_acc's own spec and one with
    # room for cnt would take them by `_meta`'s rules. The module stands in for
    # hca_persist, whose package needs aiter's JIT to import.
    work = collections.namedtuple("Workspace", "o_acc cnt")
    other = work(torch.randn(4, 2, 3), torch.arange(5, dtype=torch.int32))
    workspace = work(torch.randn(4, 2, 3), torch.arange(7, 12, dtype=torch.int32))
    hca = SimpleNamespace(_workspaces={0: other, 1: workspace})
    monkeypatch.setitem(sys.modules, "atom.model_ops.v4_kernels.hca_persist", hca)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    runner.device = torch.device("cpu", 1)
    runner.forward_vars["partials"] = torch.zeros(4, 2, 3)
    cnt = ("cnt", _t([5], "metadata", dtype="torch.int32"))
    found = ops.leaves(
        _graph(
            _leaf(ops.HCA_DECODE, ("o_acc", _t([4, 2, 3], "metadata")), cnt),
            # another operator's slot of a field's name keeps the live pick
            _leaf("aten.add_.Tensor", cnt),
            _leaf(ops.HCA_DECODE, ("cnt", _t([9], "metadata", dtype="torch.int32"))),
            layers=1,
        )["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        got = ops.Stub(runner, 1000).point(placed, decode(2), 20, found)

    asm, add, wide = got
    assert asm["metadata"] == {"o_acc": "o_acc", "cnt": "cnt"}
    assert add["metadata"] == {"cnt": "block_tables"}
    assert "ATOM's live HCA workspace has no room for cnt" in wide["refused"]
    for kwargs, _ in graphs[0]:
        assert torch.equal(kwargs["o_acc"], workspace.o_acc)
        assert torch.equal(kwargs["cnt"], workspace.cnt)


def test_a_call_cycles_a_weight_per_occurrence_on_the_cold_copies_inputs():
    # One copy already passes twice a 1-byte cache. The leaf occurs twice in
    # the step: copy 1 is copy 0 with a second weight, so a weight count past
    # the cache-sized one allocates no activation.
    runner = _Runner()
    stub = ops.Stub(runner, 1)
    stub.placed = [(fctx.ForwardContext(), {})]
    x = {"shape": [2, 3], "dtype": F32, "stride": [3, 1], "role": "activation"}
    w = x | {"shape": [3, 3], "role": "weight"}
    gemm = {"op": "x", "args": {"x": x, "w": [w]}, "occurrences": 2}
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        n, *_ = stub._plan(gemm, [{}], {}, 4, 2)
        record = stub._time(gemm, "sig", [{}], n)

    (first, snap), (second, snap1) = graphs[0][:2]
    assert second["x"] is first["x"] and snap1 is snap
    weights = [first["w"][0], second["w"][0]]
    assert weights[0] is not weights[1]
    assert all(t.shape == (3, 3) and t.stride() == (3, 1) for t in weights)
    assert all(t.device == runner.device and t.std() > 0 for t in weights)
    assert (n, record["copies"]) == (1, 2)


def test_a_packed_fp4_activation_and_weight_are_built_at_their_shape_and_stride():
    # No cast reaches torch.float4_e2m1fn_x2, so a draw cast to it refuses.
    stub = ops.Stub(_Runner(), 1)
    x = {
        "shape": [2, 3],
        "dtype": "torch.float4_e2m1fn_x2",
        "stride": [4, 1],
        "role": "activation",
    }
    built = [
        stub._tensor(x, None, False),
        stub._weight(x | {"role": "weight"}, 0, 2, "x"),
    ]

    for t in built:
        assert t.dtype == torch.float4_e2m1fn_x2
        assert (t.shape, t.stride()) == ((2, 3), (4, 1))
        assert t.view(torch.uint8).unique().numel() > 1


def test_each_weight_a_leaf_cycles_starts_where_the_allocator_starts_a_block():
    # aiter's Mega-MHC aborts the process on an `hc_scale` of three floats
    # that is not 16-byte aligned, as the second of three packed back to back
    # is; ATOM allocates each parameter alone, on a 512-byte block.
    stub = ops.Stub(_Runner(), 1)
    w = {"shape": [3], "dtype": F32, "stride": [1], "role": "weight"}

    built = [stub._weight(w, c, 3, "hc_scale") for c in range(3)]

    starts = [t.data_ptr() - built[0].data_ptr() for t in built]
    assert [s % 512 for s in starts] == [0, 0, 0] and starts[1] > 0
    assert all(t.shape == (3,) and t.std() > 0 for t in built)


def test_a_weight_captured_preshuffled_is_built_marked_and_only_that_one():
    # aiter's fused_moe_ picks its kernel by its weights' `is_shuffled`, which
    # no shape or dtype shows: a leaf built without it runs another kernel.
    moe = _leaf(
        "aiter.fused_moe_",
        ("w1", ir.Tensor((4, 3), F32, (3, 1), "weight", shuffled=True)),
        ("w2", _t([3, 4], "weight")),
    )
    [(op, _)] = ops.leaves(_graph(moe)["region"]).values()
    stub = ops.Stub(_Runner(), 1)

    copies = [stub._weight(op["args"]["w1"], c, 2, "w1") for c in (0, 1)]

    assert all(t.is_shuffled is True for t in copies)
    assert not hasattr(stub._weight(op["args"]["w2"], 0, 2, "w2"), "is_shuffled")


def test_a_call_that_fills_a_graph_alone_cycles_no_second_weight():
    # The leaf occurs twice, but one call fills `GRAPH_NS`: the graph holds
    # one call, so one copy, and no warm graph.
    stub = ops.Stub(_Runner(), 1)
    stub.placed = [(fctx.ForwardContext(), {})]
    x = {"shape": [2, 3], "dtype": F32, "stride": [3, 1], "role": "activation"}
    w = x | {"shape": [3, 3], "role": "weight"}
    gemm = {"op": "x", "args": {"x": x, "w": [w]}, "occurrences": 2}
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(len(calls))
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], ops.GRAPH_NS * 2)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time(gemm, "sig", [{}], 1)

    assert graphs == [1]
    assert (record["copies"], record["calls"], record["warm_ns"]) == (1, 1, None)


def test_a_copy_past_the_cold_ones_takes_its_own_cold_copy_s_inputs_and_is_logged(
    monkeypatch, capsys
):
    # A [2, 3] input and a [3, 3] weight are 60 bytes a call: 2 copies pass
    # twice a 30-byte cache. The leaf occurs in four layers, so copies 2 and 3
    # are copies 0 and 1 with the third and fourth weights.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner = _Runner()
    stub = ops.Stub(runner, 30)
    mm = _leaf(
        "aten.mm.default",
        ("self", _t([2, 3], "activation")),
        ("mat2", _t([3, 3], "weight")),
    )
    found = ops.leaves(_graph(mm, layers=4)["region"])
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = stub.point(placed, decode(2), 20, found)

    cold = [kwargs for kwargs, _ in graphs[0]]
    assert cold[1]["self"] is not cold[0]["self"]
    assert cold[2]["self"] is cold[0]["self"] and cold[3]["self"] is cold[1]["self"]
    assert len({id(c["mat2"]) for c in cold[:4]}) == 4
    assert all(c["mat2"] is cold[i % 4]["mat2"] for i, c in enumerate(cold))
    assert record["copies"] == 4 and "over 4 copies" in capsys.readouterr().out


def test_a_leaf_that_occurs_once_takes_a_weight_per_cache_sized_copy(monkeypatch):
    # A [2, 3] input and a [3, 3] weight are 60 bytes a call: 3 copies pass
    # twice a 60-byte cache. The leaf occurs once in the step, and each copy
    # still takes a weight of its own, as it takes an input of its own.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    stub = ops.Stub(_Runner(), 60)
    mm = _leaf(
        "aten.mm.default",
        ("self", _t([2, 3], "activation")),
        ("mat2", _t([3, 3], "weight")),
    )
    found = ops.leaves(_graph(mm, layers=1)["region"])
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    monkeypatch.setattr(ops, "_kernels", lambda fn, kwargs: (["k"], [None], 1.0))
    graphs = []
    monkeypatch.setattr(
        ops,
        "_replay",
        lambda fn, calls, *_: graphs.append(calls) or [1.0] * ops.REPEATS,
    )

    [record] = stub.point(placed, decode(2), 20, found)

    cold = [kwargs for kwargs, _ in graphs[0]]
    assert [op["occurrences"] for op, _ in found.values()] == [1]
    assert len({id(c["mat2"]) for c in cold[:3]}) == 3
    assert all(c["mat2"] is cold[i % 3]["mat2"] for i, c in enumerate(cold))
    assert record["copies"] == 3


def test_copy_c_rotates_weights_and_instances_and_clones_past_the_first_round():
    runner = _Runner()
    rope = torch.nn.Module()
    rope.register_buffer("cos_sin_cache", torch.ones(4))
    runner.model.append(rope)
    stub = ops.Stub(runner, 10_000)
    op = {
        "op": "aten.mm.default",
        "args": {
            "self": {
                "shape": [2, 3],
                "dtype": F32,
                "stride": [3, 1],
                "role": "metadata",
            },
            "mat2": {"shape": [3, 3], "dtype": F32, "stride": [3, 1], "role": "weight"},
            "rope": {"module": None},
            "layer": {"context": None},
            "out_dtype": "torch.bfloat16",
        },
        "occurrences": 4,
    }
    live = torch.ones(2, 3)
    stub.placed = [(f"snap{p}", {("sig", "self"): ("x", live + p)}) for p in (0, 1)]
    instances = [{"rope": "2", "layer": f"model.layers.{i}.attn"} for i in (0, 1)]

    copies = [stub._copy(op, "sig", instances, c) for c in range(6)]

    weights = [kw["mat2"] for kw, _ in copies]
    assert [kw["layer"] for kw, _ in copies] == [
        "model.layers.0.attn",
        "model.layers.1.attn",
    ] * 3
    assert [snap for _, snap in copies] == [
        "snap0",
        "snap0",
        "snap1",
        "snap1",
        "snap0",
        "snap0",
    ]
    # one random weight per occurrence of the leaf, copy c taking the c-th,
    # every one a slice of one tensor
    assert len({w.data_ptr() for w in weights[:4]}) == 4
    assert {w.untyped_storage().data_ptr() for w in weights} == {
        weights[0].untyped_storage().data_ptr()
    }
    assert weights[4] is weights[0] and weights[5] is weights[1]
    assert all(w.shape == (3, 3) and w.stride() == (3, 1) for w in weights)
    assert copies[3][0]["self"] is stub.placed[1][1][("sig", "self")][1]
    assert copies[4][0]["self"].data_ptr() != copies[0][0]["self"].data_ptr()
    assert copies[3][0]["rope"] is rope
    assert copies[4][0]["rope"] is not rope
    assert copies[0][0]["out_dtype"] is torch.bfloat16


def test_a_referenced_module_s_meta_parameters_are_filled_as_load_dummy_xavier(
    request, tmp_path
):
    # Every parameter of ATOM's model is on the meta device: a leaf reaching
    # one through a module path or its layer's context key reads it on the
    # device, filled as ATOM's `--load_dummy xavier` fills it.
    if "COMPASS_ARCH_DECLARED" not in os.environ:
        # ATOM's loader imports aiter, which needs an arch declared: once per
        # process, so in a process of its own.
        env = {**os.environ, "COMPASS_ARCH_DECLARED": "1"}
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + [f"{__file__}::{request.node.name}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        return
    driverless.install(str(tmp_path), "gfx942")
    layers = {"module": torch.nn.Module(), "context": torch.nn.Module()}
    for layer in layers.values():
        layer.A_log = torch.nn.Parameter(torch.empty(4, device="meta"))
        layer.conv1d = torch.nn.Linear(3, 2, device="meta")
    runner = _Runner({KEY: layers["context"]})
    runner.model.append(layers["module"])
    stub = ops.Stub(runner, 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]

    for kind, key in (("module", "2"), ("context", KEY)):
        op = {"op": "x", "args": {"layer": {kind: None}}}
        stub._copy(op, "sig", [{"layer": key}], 0)

    for layer in layers.values():
        assert {p.device.type for p in layer.parameters()} == {"cpu"}
        # 1-D and bias as xavier fills them; the declared device stubs uniform_
        assert torch.equal(layer.A_log, torch.ones(4))
        assert torch.equal(layer.conv1d.bias, torch.zeros(2))
    assert runner.model[0].weight.is_meta  # a module no leaf references


class _Route:
    """V4.1's `FusedRoute` as a leaf binds it: a callable that is no module,
    held by its MoE layer's experts, holding them and its gate's bias."""

    def __init__(self, layer, bias):
        self.layer, self.bias, self.routed_scale = layer, bias, 2.5

    def __call__(self, router_logits):
        raise AssertionError("the op bench runs no forward")


def test_an_object_a_leaf_calls_reads_its_meta_tensors_filled_on_the_device(
    request, tmp_path
):
    # `FusedRoute`'s kernel read its gate's bias, a meta parameter, at address
    # 0, and faulted on the card: at DEPA2 on one card, each of its leaves
    # refused as "the measuring process died". Each copy reads the bias on
    # the device, filled as a bias; the experts the object holds are no
    # tensor of its own, and stay on the meta device.
    if "COMPASS_ARCH_DECLARED" not in os.environ:
        # ATOM's loader imports aiter, which needs an arch declared: once per
        # process, so in a process of its own.
        env = {**os.environ, "COMPASS_ARCH_DECLARED": "1"}
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            + [f"{__file__}::{request.node.name}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-4000:]
        return
    driverless.install(str(tmp_path), "gfx942")
    experts = torch.nn.Linear(3, 2, device="meta")
    gate = torch.nn.Linear(3, 4, device="meta")
    experts.fused_route = _Route(experts, gate.bias)
    runner = _Runner()
    runner.model.append(experts)
    stub = ops.Stub(runner, 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    op = {"op": "x", "args": {"self": {"module": None}}}

    first, fresh = (
        stub._copy(op, "sig", [{"self": "2.fused_route"}], c)[0]["self"] for c in (0, 1)
    )

    assert first is experts.fused_route and fresh is not first
    for route in (first, fresh):
        assert route.bias.device.type == "cpu"
        assert torch.equal(route.bias, torch.zeros(4))
        assert route.layer is experts and route.routed_scale == 2.5
    assert fresh.bias.data_ptr() != first.bias.data_ptr()
    assert experts.weight.is_meta


@pytest.mark.parametrize("copies", [1, 8])
def test_every_cold_and_warm_graph_holds_calls_calls_at_any_copies(copies):
    # A replay's fixed cost is spread over a graph's calls: a count that moved
    # with the copies would move each price by its copies.
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(len(calls))
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], copies)

    assert graphs == [ops.CALLS] * (2 if copies > 1 else 1)
    assert (record["copies"], record["calls"]) == (copies, ops.CALLS)


@pytest.mark.parametrize(
    "call_ns, calls, copies",
    [
        (ops.GRAPH_NS / 1000, ops.CALLS, 8),  # short: every graph holds CALLS
        (ops.GRAPH_NS / 10, 10, 8),
        (ops.GRAPH_NS / 3.5, 3, 3),  # fewer calls than copies: one copy a call
        (ops.GRAPH_NS * 50, 1, 1),  # past the cap: at least one call
    ],
)
def test_a_long_call_fills_a_graph_to_graph_ns_and_has_no_warm_graph(
    call_ns, calls, copies
):
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    graphs = []

    def replay(fn, cycle, flush=None):
        graphs.append(len(cycle))
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], call_ns)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], 8)

    assert graphs == [calls] * (2 if calls == ops.CALLS else 1)
    assert (record["copies"], record["calls"]) == (copies, calls)
    assert (record["warm_ns"] is None) == (calls < ops.CALLS)


@pytest.mark.parametrize("queried, copies", [(True, 4), (True, 3), (False, 3)])
def test_a_warm_call_takes_its_cold_call_s_occurrence_on_that_one_s_first_copy(
    queried, copies
):
    # copies alternate the tail's batch ids, 0..3, and layer 39's, -1 (`QUERIED`)
    stub = ops.Stub(_Runner(), 10_000)
    tail = torch.arange(4, dtype=torch.int32)
    stub.placed = [(fctx.ForwardContext(), {("sig", "batch_ids"): ("tail", tail)})]
    if queried:
        stub.later = {(0, "sig", "batch_ids"): ("q", torch.full_like(tail, -1))}
    spec = {"shape": [4], "stride": [1], "dtype": "torch.int32", "role": "metadata"}
    op = {"op": "scan", "args": {"batch_ids": spec}, "occurrences": 2}
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append([(id(c), c[0]["batch_ids"][0].item()) for c in calls])
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        stub._time(op, "sig", [{}], copies)

    cold, warm = ([b for _, b in g] for g in graphs)
    assert warm == cold and (-1 in cold) == queried
    assert len({c for c, _ in graphs[1]}) == 1 + queried


@pytest.mark.parametrize(
    "call_ns, copies, calls, other",
    [(1.0, 12, ops.CALLS, ops.CALLS), (ops.GRAPH_NS // 11, 10, 10, 11)],
)
def test_each_occurrence_of_a_queried_leaf_takes_as_many_copies_and_calls(
    monkeypatch, call_ns, copies, calls, other
):
    # Two leaves of two occurrences, 200 bytes a call: 11 copies pass twice
    # 1000 bytes. The scan's later occurrence takes its own ids, all -1
    # (`QUERIED`): its copies round up to 12, each on activations of its own,
    # and where 11 calls fill `GRAPH_NS`, its calls down to 10, so each
    # occurrence takes half the calls. The other, with no later binding,
    # keeps 11 copies and its calls.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    args = ("ids", _t([25], "activation")), ("x", _t([25], "activation"))
    leaves = _leaf("aiter.scan", *args), _leaf("aiter.other", *args)
    found = ops.leaves(_graph(*leaves, layers=2)["region"])
    [sig] = [s for s, (op, _) in found.items() if op["op"] == "aiter.scan"]
    queries, prepare = torch.full((25,), -1.0), ops.Stub._prepare

    def preparing(stub, batch):
        prepare(stub, batch)
        stub.later[len(stub.placed) - 1, sig, "ids"] = ("queries", queries)

    monkeypatch.setattr(ops.Stub, "_prepare", preparing)
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append([kwargs for kwargs, _ in calls])
        return [1.0] * ops.REPEATS

    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], call_ns)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        scan, rest = ops.Stub(_Runner(), 1000).point(placed, decode(2), 20, found)

    taken = [bool((kwargs["ids"] == -1).all()) for kwargs in graphs[0]]
    assert scan["later"] == {"ids": "queries"} and "later" not in rest
    assert (taken.count(False), taken.count(True)) == (calls // 2, calls // 2)
    assert len({id(kwargs["x"]) for kwargs in graphs[0]}) == copies
    got = [(r["copies"], r["calls"], r["footprint_bytes"]) for r in (scan, rest)]
    assert got == [(copies, calls, copies * 200), (11, other, 11 * 200)]


def test_a_replay_rests_the_host_a_share_of_each_replay_after_it(monkeypatch):
    # Replay i takes i + 1 ms on a stand-in clock; the host idles `REST` of that
    # after every replay, warmups included, which keeps a leaf off the lower
    # memory clock it reaches back to back.
    assert ops.REST > 0
    clock, slept = [0], []

    class Graph:
        def replay(self):
            clock[0] += len(slept) + 1

    class Event:
        def __init__(self, enable_timing):
            self.synchronize = lambda: None

        def record(self):
            self.at = clock[0]

        def elapsed_time(self, end):
            return end.at - self.at

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    _captures(monkeypatch)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(ops.time, "sleep", slept.append)

    ops._replay(lambda: None, [({}, fctx._forward_context)])

    replays = range(ops.WARMUPS + ops.REPEATS)
    assert slept == [(i + 1) * ops.REST / 1e3 for i in replays]


def test_each_cold_replay_follows_one_read_of_cold_caches_and_a_warm_one_none(
    monkeypatch,
):
    # 256 copies under twice the cache leave a leaf warm unless the cache is
    # read over before each replay, before the ranks start together; a write
    # would leave it dirty. The warm graph is the leaf on one copy.
    seen = []
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    top = torch.Tensor.max

    def read(t, *args, **kwargs):
        seen.append("read" if t is stub.flush else "other")
        return top(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "max", read)
    monkeypatch.setattr(ops, "_together", lambda: seen.append("together"))
    monkeypatch.setattr(
        torch.cuda,
        "CUDAGraph",
        lambda: SimpleNamespace(replay=lambda: seen.append("replay")),
    )
    _captures(monkeypatch)
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        lambda enable_timing: SimpleNamespace(
            record=lambda: seen.append("event"),
            synchronize=lambda: None,
            elapsed_time=lambda end: 1.0,
        ),
    )
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
    ):
        stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], 8)

    assert stub.flush.nbytes == ops.COLD * 10_000
    assert stub.flush._version == 0  # never written
    replays = ops.WARMUPS + ops.REPEATS
    warm = ["together", "event", "replay", "event"]
    assert seen == (["read"] + warm) * replays + warm * replays


def test_a_capture_waits_for_the_driver_to_clear_a_release_and_a_capped_wait_is_recorded(
    monkeypatch,
):
    # Each capture returns 8 GiB the allocator held. The cold graph's clear
    # lands at the card's third reading after its release, and its wait ends
    # there; the warm graph's never lands, and its wait ends at the cap.
    gib = 1 << 30
    readings = [20 * gib, 20 * gib, 20 * gib, 12 * gib, 20 * gib]
    read, captured = [], []
    monkeypatch.setattr(ops, "CLEAR_S", 0.05)
    monkeypatch.setattr(ops, "_waited", ops.Counter())
    monkeypatch.setattr(
        ops, "_vram_used", lambda: read.append(1) or readings[min(len(read), 5) - 1]
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", iter([8 * gib, 0] * 2).__next__)

    class Graph(_Capture):
        def __enter__(self):
            captured.append(len(read))

    def event(enable_timing):
        return SimpleNamespace(
            record=lambda: None, synchronize=lambda: None, elapsed_time=lambda e: 1.0
        )

    _captures(monkeypatch, Graph)
    monkeypatch.setattr(
        torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None)
    )
    monkeypatch.setattr(torch.cuda, "Event", event)
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
    ):
        record = stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], 8)

    assert captured[0] == 4  # the cold graph captured once the 12 GiB reading came
    assert len(read) > 6  # the warm graph's wait read until the cap
    assert record["release_capped"] == 1
    assert ops.CLEAR_S <= record["release_wait_s"] < ops.CLEAR_S + 1
    assert not ops._waited  # taken by the point


def test_copies_past_the_cache_sized_ones_cycle_instances_on_their_activations(
    monkeypatch,
):
    # One call's 1056 bytes pass twice a 600-byte cache in two copies: four
    # layers take four copies, and only the first two allocate activations.
    layers = {f"model.layers.{i}.attn": SimpleNamespace(layer_num=i) for i in range(4)}
    kv = {
        f"layer_{i}": SimpleNamespace(k_cache=torch.zeros(64, 16, 4)) for i in range(4)
    }
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", kv)
    runner = _Runner(layers)
    q = ("q", _t([2, 4], "activation"))
    found = ops.leaves(
        _graph(_leaf("x", q, ("layer", ir.ContextRef(KEY)), key=KEY))["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    graphs = []

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    stub = ops.Stub(runner, 600)
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        [record] = stub.point(placed, decode(2), 20, found)

    assert [kw["layer"] for kw, _ in graphs[0][:4]] == list(layers)
    qs = [kw["q"] for kw, _ in graphs[0]]
    assert qs[0] is not qs[1]
    assert all(q is qs[c % 2] for c, q in enumerate(qs))
    assert record["copies"] == 4


def test_a_graph_over_placements_reads_one_clone_of_metadata_none_changed(
    monkeypatch,
):
    # The leaf prepares on the host for the last `cu_seqlens_q` it saw, by
    # identity, as linear attention does its chunk indices; a capture cannot.
    # Every placement's forward leaves it unchanged.
    layers = {f"model.layers.{i}.attn": SimpleNamespace(layer_num=i) for i in (0, 1)}
    kv = {f"layer_{i}": SimpleNamespace(k_cache=torch.zeros(64, 16, 4)) for i in (0, 1)}
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", kv)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32)
    meta = functools.partial(fctx.AttentionMetaData, cu_seqlens_q=cu)
    monkeypatch.setattr(fctx, "AttentionMetaData", meta)
    runner = _Runner(layers)
    q = ("q", _t([2, 4], "activation"))
    leaf = _leaf("x", q, ("layer", ir.ContextRef(KEY)), key=KEY)
    found = ops.leaves(_graph(leaf, layers=2)["region"])
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    prepared, capturing = {}, []

    def call(**kwargs):
        cu = fctx.get_forward_context().attn_metadata.cu_seqlens_q
        if prepared.get("cu") is not cu:
            assert not capturing, "operation not permitted when stream is capturing"
            prepared["cu"] = cu

    class Graph(_Capture):
        def __enter__(self):
            capturing.append(self)

        def __exit__(self, *exc):
            capturing.clear()

    def event(enable_timing):
        return SimpleNamespace(
            record=lambda: None, synchronize=lambda: None, elapsed_time=lambda e: 1.0
        )

    _captures(monkeypatch, Graph)
    monkeypatch.setattr(
        torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None)
    )
    monkeypatch.setattr(torch.cuda, "Event", event)
    stub = ops.Stub(runner, 5_000)
    with (
        patch.object(ops, "_function", return_value=call),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
    ):
        [record] = stub.point(placed, decode(2), 20, found)

    assert "refused" not in record
    assert record["placements"] == 5


def test_a_replay_prices_each_timed_replay_per_call_each_under_its_context(
    monkeypatch,
):
    # Replay i of the graph takes i + 1 ms on a stand-in clock; warmups are not
    # timed, and a price is per call of the graph.
    clock, seen = [0, 0], []

    class Graph:
        def replay(self):
            clock[1] += 1
            clock[0] += clock[1]

    class Event:
        def __init__(self, enable_timing):
            self.synchronize = lambda: None

        def record(self):
            self.at = clock[0]

        def elapsed_time(self, end):
            return end.at - self.at

    monkeypatch.setattr(fctx, "_forward_context", fctx._forward_context)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    _captures(monkeypatch)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    calls = [({"x": i}, f"snap{i}") for i in range(4)]

    times = ops._replay(lambda x: seen.append((x, fctx._forward_context)), calls)

    # the first call once on the capture's stream, then the capture
    assert seen == [(0, "snap0")] + [(i, f"snap{i}") for i in range(4)]
    timed = range(ops.WARMUPS, ops.WARMUPS + ops.REPEATS)
    assert times == [(i + 1) * 1e6 / 4 for i in timed]


def test_a_graph_s_first_call_runs_once_on_its_capture_stream_before_the_capture(
    monkeypatch,
):
    # aiter's Mega-MHC grows a scratch per stream, and refuses to while that
    # stream captures; the leaf's eager call grew the current stream's. The
    # capture's stream waits for the current one, its call grows its own,
    # the current one waits for it, and the capture's release follows.
    log, scratch, capturing = [], set(), []

    class Stream(_Stream):
        def wait_stream(self, other):
            log.append(f"{self} waits for {other}")

    current = [Stream("main")]

    class Graph(_Capture):
        capture_stream = Stream("capture")

        def __enter__(self):
            current.append(self.capture_stream)
            capturing.append(self)

        def __exit__(self, *exc):
            capturing.clear()
            current.pop()

    @contextlib.contextmanager
    def stream(s):
        current.append(s)
        yield
        current.pop()

    def mega_mhc():
        if current[-1] not in scratch:
            if capturing:
                raise RuntimeError("Warm up Mega-MHC scratch on the capture stream")
            scratch.add(current[-1])
        log.append(f"call on {current[-1]}")

    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    event.elapsed_time = lambda end: 1.0
    for name, value in {
        "CUDAGraph": lambda: SimpleNamespace(replay=lambda: None),
        "graph": Graph,
        "Event": lambda enable_timing: event,
        "current_stream": lambda: current[-1],
        "stream": stream,
        "is_current_stream_capturing": lambda: bool(capturing),
        "default_generators": (_Generator(),),
        "current_device": lambda: 0,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(ops, "_release", lambda: log.append("release"))
    monkeypatch.setattr(fctx, "_forward_context", fctx._forward_context)
    mega_mhc()  # the leaf's eager call, as `Stub._time` makes it

    ops._replay(mega_mhc, [({}, fctx._forward_context)] * 2)

    assert log == [
        "call on main",
        "capture waits for main",
        "call on capture",
        "main waits for capture",
        "release",
        "call on capture",
        "call on capture",
    ]


def test_a_capture_that_fails_refuses_its_leaf_and_the_next_draws_its_activations(
    monkeypatch,
):
    # HIP's capture end refuses a graph a call invalidated and leaves its
    # stream current and still capturing, and the generator in capture: a
    # draw then raises, and so does the next capture on that stream. A graph
    # a garbage collection frees in a capture would end the process.
    world = {"stream": _Stream("main"), "capturing": set(), "generator": "free"}
    collecting = []
    randn = torch.randn

    def draw(*args, **kwargs):
        if world["generator"] != "free":
            raise RuntimeError("Offset increment outside graph capture")
        return randn(*args, **kwargs)

    class Capture:
        capture_stream = _Stream("capture")

        def __init__(self, graph, capture_error_mode):
            restore = lambda *_: world.update(stream=self.found)
            self.stream_ctx = SimpleNamespace(__exit__=restore)

        def __enter__(self):
            if "capture" in world["capturing"]:
                raise RuntimeError("Cannot register the state during capturing")
            self.found = world["stream"]
            collecting.append(gc.isenabled())
            world.update(stream="capture", generator="capturing")
            world["capturing"].add("capture")

        def __exit__(self, *exc):
            if world.pop("invalid", False):
                raise RuntimeError("operation failed due to a previous error")
            world["capturing"].discard("capture")
            world["generator"] = "free"
            self.stream_ctx.__exit__()

    @contextlib.contextmanager
    def stream(s):
        found, world["stream"] = world["stream"], s
        yield
        world["stream"] = found

    def function(name):
        def call(**kwargs):
            if name == "aten.neg.default" and world["stream"] in world["capturing"]:
                world["invalid"] = True

        return call

    generator = SimpleNamespace(
        clone_state=lambda: "fresh",
        graphsafe_set_state=lambda s: world.update(generator=s == "fresh" and "free"),
    )
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    event.elapsed_time = lambda end: 1.0
    for name, value in {
        "CUDAGraph": lambda: SimpleNamespace(replay=lambda: None),
        "graph": Capture,
        "Event": lambda enable_timing: event,
        "current_stream": lambda: world["stream"],
        "stream": stream,
        "is_current_stream_capturing": lambda: world["stream"] in world["capturing"],
        "default_generators": (generator,),
        "current_device": lambda: 0,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch, "randn", draw)
    monkeypatch.setattr(ops, "_end_capture", world["capturing"].discard, raising=False)
    monkeypatch.setattr(ops, "_function", function)
    monkeypatch.setattr(ops, "_kernels", lambda fn, kwargs: (["k"], [None], 1.0))
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    time = ops.Stub._time
    _, [_, point] = _measuring(monkeypatch)
    monkeypatch.setattr(ops.Stub, "_time", time)

    neg, abs_ = ops.measure(None, [point], 10_000)

    assert "previous error" in neg["refused"]
    assert "refused" not in abs_ and abs_["cold_ns"] > 0
    assert world == {"stream": "main", "capturing": set(), "generator": "free"}
    assert collecting == [False] * 3 and gc.isenabled()


class _Generator(torch.Generator):
    """A host generator that is in capture or not, as a CUDA one is; set to a
    clone's state, it is not."""

    capturing = False

    def clone_state(self):
        return None

    def graphsafe_set_state(self, state):
        self.capturing = False


def _forced(monkeypatch, end=lambda: None):
    """ATOM's `rejection_sample` at a forced acceptance of two rows on the
    host, its top-k and Triton kernel stood in, each launch recording whether
    it was in a capture, under a stand-in capture that checks a draw as torch
    does: in a capture, from a generator its graph registered before it
    began; outside one, from none still in capture. A capture whose `end`
    raises, as HIP's does on a graph a call invalidated, leaves them in it.

    ATOM's rejection sampler imports aiter's Triton fusions, which under aiter
    v0.1.32-44 read the device's arch at import: each test calling this runs
    in a process that declares one (`on_arch_apart`)."""
    from atom.model_ops import rejection_sampler as rs

    capturing, launched, rand, synthetic = [], [], torch.rand, _Generator()
    wrong = ("Offset increment outside graph capture", "not in capture mode")

    class Graph:
        def __init__(self):
            self.registered, self.replay = [], lambda: None

        def register_generator_state(self, generator):
            assert not capturing, "Cannot register the state during capturing"
            self.registered.append(generator)

    class Capture:
        capture_stream = _Stream("capture")

        def __init__(self, graph, capture_error_mode):
            self.graph = graph

        def __enter__(self):
            capturing.append(self)
            for generator in self.graph.registered:
                generator.capturing = True

        def __exit__(self, *exc):
            capturing.pop()
            end()
            for generator in self.graph.registered:
                generator.capturing = False

    def draw(*args, generator=None, **kwargs):
        if generator is not None and generator.capturing != bool(capturing):
            raise RuntimeError(wrong[bool(capturing)])
        return rand(*args, generator=generator, **kwargs)

    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    event.elapsed_time = lambda end: 1.0
    for name, value in {
        "CUDAGraph": Graph,
        "graph": Capture,
        "Event": lambda enable_timing: event,
        "current_stream": lambda: _Stream("main"),
        "stream": lambda s: contextlib.nullcontext(),
        "is_current_stream_capturing": lambda: False,
        "default_generators": (_Generator(),),
        "current_device": lambda: 0,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(torch, "rand", draw)
    monkeypatch.setattr(ops.time, "sleep", lambda s: None)
    monkeypatch.setattr(rs, "_SYNTHETIC_GENERATORS", {torch.device("cpu"): synthetic})
    monkeypatch.setattr(rs, "topk_select", lambda t, k, tie: torch.topk(t, k))
    kernel = {(2,): lambda *a, **k: launched.append(bool(capturing))}
    monkeypatch.setattr(rs, "rejection_synthetic_sample_kernel", kernel)
    kwargs = {
        "input_ids": torch.zeros(12, dtype=torch.int32),
        "target_logits_indices": torch.arange(10),
        "num_spec_steps": 5,
        "cu_num_draft_tokens": torch.tensor([5, 10], dtype=torch.int32),
        "ratio": None,
        "target_logits": torch.ones(10, 8),
        "bonus_token_ids": torch.zeros(2, 1, dtype=torch.int32),
        "bonus_logits_indices": torch.tensor([5, 11]),
        "synthetic_acceptance_rates": (1.0, 1.0, 0.0, 0.0, 0.0),
    }
    return rs.rejection_sample, kwargs, synthetic, launched


def test_a_forced_acceptance_is_captured_drawing_from_atom_s_own_generator(
    monkeypatch, request
):
    if handed_on(request, "gfx950"):  # see `_forced`
        return
    # ATOM's forced acceptance draws from a generator of its own, made and
    # seeded by the leaf's eager call; a capture registers only the default
    # generator, and a draw from any other in it raises.
    sample, kwargs, synthetic, launched = _forced(monkeypatch)
    sample(**kwargs)  # the leaf's eager call, as `Stub._time` makes it

    times = ops._replay(sample, [(kwargs, fctx._forward_context)] * 4)

    assert times == [1e6 / 4] * ops.REPEATS
    # the eager call, the first call once on the capture's stream, the graph
    assert launched == [False] * 2 + [True] * 4 and not synthetic.capturing


def test_a_failed_capture_leaves_atom_s_forced_acceptance_generator_out_of_it(
    monkeypatch, request
):
    if handed_on(request, "gfx950"):  # see `_forced`
        return

    # A generator left in capture raises at ATOM's next eager draw from it.
    def end():
        raise RuntimeError("operation failed due to a previous error")

    sample, kwargs, synthetic, launched = _forced(monkeypatch, end)
    sample(**kwargs)

    with pytest.raises(RuntimeError, match="previous error"):
        ops._replay(sample, [(kwargs, fctx._forward_context)])
    sample(**kwargs)

    assert launched == [False, False, True, False] and not synthetic.capturing


def test_a_device_argument_is_the_rank_s_own_device():
    # The capture ran on device 0: on another rank a call there would leave
    # the rank's device, and its capture.
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    args = {"size": [1, 2], "dtype": "torch.float32", "device": "cuda:0"}
    op = {"op": "aten.empty.memory_format", "args": args}

    kwargs, _ = stub._copy(op, "sig", [{}], 0)

    assert kwargs == {**args, "dtype": torch.float32, "device": _Runner.device}


@pytest.mark.parametrize("splits, room", [(1, 2 * 2 * 4 * 8), (5, 2 * 4 * 8)])
def test_v4_nm_output_at_one_kv_split_has_room_for_the_fp32_stride(splits, room):
    # At one split aiter's kernel writes its BF16 output at the FP32 split
    # stride; an exact buffer let it write past the end and kill the process.
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    out = {"shape": [2, 4, 8], "dtype": "torch.bfloat16", "stride": [32, 8, 1]}
    args = {"output": out | {"role": "activation"}, "num_kv_splits": splits}
    op = {"op": "aiter.mla:mla_decode_fwd_v4_nm", "args": args}

    built = stub._copy(op, "sig", [{}], 0)[0]["output"]

    assert (built.shape, built.stride(), built.storage_offset()) == (
        (2, 4, 8),
        (32, 8, 1),
        0,
    )
    assert built.dtype == torch.bfloat16 and ops._room(built) == room


@pytest.mark.parametrize("rows, stride, k", [(512, 256, 512), (128, 64, 2048)])
def test_the_decode_top_k_launches_the_scratch_aiter_sizes_for_its_rows_stride_and_k(
    rows, stride, k
):
    # V4.1-Flash's prefill T=512 B=1 graph holds both calls, each with its
    # scratch at the one byte the capture's sizing answers; each copy takes
    # the bytes aiter's own query sizes for the call.
    from aiter.ops import topk

    def spec(shape, dtype):
        steps = [shape[1], 1] if len(shape) == 2 else [1]
        return {"shape": shape, "dtype": dtype, "stride": steps, "role": "activation"}

    args = {
        "logits": spec([rows, stride], F32),
        "next_n": 1,
        "seqLens": spec([rows], "torch.int32"),
        "indices": spec([rows, k], "torch.int32"),
        "numRows": rows,
        "stride0": stride,
        "stride1": 1,
        "k": k,
        "workspace": spec([1], "torch.uint8"),
        "stable": True,
    }
    op = {"op": "aiter._top_k_per_row_decode.default", "args": args}
    asked, graphs = [], []

    def size(*query):  # aiter's query, which needs a device
        asked.append(query)
        return 16 * query[0] * query[1]

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    with (
        patch.object(topk, "topk_ob_workspace_size", side_effect=size),
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time(op, "sig", [{}], 2)

    want = 16 * rows * stride
    assert set(asked) == {(rows, stride, k, True)}
    launched = {id(kwargs["workspace"]): kwargs["workspace"] for kwargs, _ in graphs[0]}
    assert len(launched) == 2  # a scratch of its own each cold copy
    for scratch in launched.values():
        assert (scratch.dtype, scratch.shape) == (torch.uint8, (want,))
        assert scratch.device == _Runner.device
    assert record["workspace_bytes"] == want


@pytest.mark.parametrize(
    "stable, multi, queries, launched, scratches",
    [
        (None, True, {"use", "mb"}, 1024, 1),  # a capture leaves out stable=False
        (False, False, {"use", "ob"}, 700, 2),
        (True, True, {"ob"}, 700, 2),
    ],
)
def test_the_prefill_top_k_launches_the_workspace_aiter_builds_for_its_path(
    stable, multi, queries, launched, scratches
):
    # Where the device says so and the call is not stable, the multi-block
    # path, on aiter's one cached buffer, zeroed, its size rounded up to a
    # power of two; otherwise the one-block path, on scratch of its own each
    # cold copy. Both sized for prefill.
    from aiter.ops import topk
    from aiter.utility import graph_alloc

    rows, stride, k = 4, 65536, 2048

    def spec(shape, dtype):
        steps = [shape[1], 1] if len(shape) == 2 else [1]
        return {"shape": shape, "dtype": dtype, "stride": steps, "role": "activation"}

    args = {
        "logits": spec([rows, stride], F32),
        "rowStarts": spec([rows], "torch.int32"),
        "rowEnds": spec([rows], "torch.int32"),
        "indices": spec([rows, k], "torch.int32"),
        "values": None,
        "numRows": rows,
        "stride0": stride,
        "stride1": 1,
        "k": k,
        "workspace": spec([1], "torch.uint8"),
    } | ({} if stable is None else {"stable": stable})
    op = {"op": "aiter._top_k_per_row_prefill.default", "args": args}
    asked, graphs = [], []

    def query(name, answer):  # aiter's queries, which need a device
        return lambda *q: asked.append((name, *q)) or answer

    def replay(fn, calls, flush=None):
        graphs.append(calls)
        return [1.0] * ops.REPEATS

    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    stream = SimpleNamespace(cuda_stream=0)
    topk._get_topk_mb_workspace_keyed.cache_clear()
    with (
        patch.object(topk, "topk_use_mulblocks", query("use", multi)),
        patch.object(topk, "topk_mb_workspace_size", query("mb", 1000)),
        patch.object(topk, "topk_ob_workspace_size", query("ob", 700)),
        # the device's stream and memory pool aiter's cached buffer is kept in,
        # and the stream's graph capture, which aiter keys it by: none
        patch.object(torch.cuda, "current_stream", lambda device: stream),
        patch.object(topk, "persistent_alloc", lambda device: contextlib.nullcontext()),
        patch.object(graph_alloc, "_capture_id", lambda stream: None),
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_kernels", return_value=(["k"], [None], 1.0)),
        patch.object(ops, "_replay", side_effect=replay),
    ):
        record = stub._time(op, "sig", [{}], 2)
        cached = topk.get_topk_mb_workspace(_Runner.device, 1000)
    topk._get_topk_mb_workspace_keyed.cache_clear()

    assert {q[0] for q in asked} == queries
    assert {q[1:] for q in asked if q[0] != "use"} == {(rows, stride, k, False)}
    assert {q[1:] for q in asked if q[0] == "use"} <= {(rows, stride)}
    used = {id(kwargs["workspace"]): kwargs["workspace"] for kwargs, _ in graphs[0]}
    assert len(used) == scratches
    for scratch in used.values():
        assert (scratch.dtype, scratch.shape) == (torch.uint8, (launched,))
        assert scratch.device == _Runner.device
        if "mb" in queries:
            assert scratch is cached and not scratch.any()
    assert record["workspace_bytes"] == launched


@pytest.mark.parametrize(
    "decoding, rows, stride, scratch, copies",
    [
        (False, 8192, 2048, 8_388_863, 6),
        (False, 1024, 32768, 16_777_471, 4),
        (True, 512, 2048, 524_543, 94),
    ],
)
def test_a_top_k_leaf_s_copies_and_footprint_count_the_scratch_it_launches(
    monkeypatch, decoding, rows, stride, scratch, copies
):
    # The graph holds one byte of scratch; aiter sizes it as on MI455 for the
    # two calls an 8192-token prefill makes at indexer budget 2048, from empty
    # and ending at 128K, and for a 512-row decode whose row stride is its
    # context.
    from aiter.ops import topk

    sizes = {(rows, stride, 512, decoding): scratch}
    monkeypatch.setattr(topk, "topk_ob_workspace_size", lambda *q: sizes[q])
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda self, op, s, i, n: {"copies": n})
    vector = _t([rows], "activation", [1], "torch.int32")
    args = [
        ("logits", _t([rows, stride], "activation", [stride, 1])),
        *[(s, vector) for s in ("seqLens",) if decoding],
        *[(s, vector) for s in ("rowStarts", "rowEnds") if not decoding],
        ("indices", _t([rows, 512], "activation", [512, 1], "torch.int32")),
        ("numRows", rows),
        ("stride0", ir.Affine(1, 0) if decoding else stride),
        ("k", 512),
        ("workspace", _t([1], "activation", [1], "torch.uint8")),
        ("stable", True),
    ]
    phase = "decode" if decoding else "prefill"
    leaf = _leaf(f"aiter._top_k_per_row_{phase}.default", *args)
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=256, batch=lambda view, b, s: (b, s))
    shape = decode(2) if decoding else prefill(6, 2)

    [record] = ops.Stub(_Runner(), 256 << 20).point(placed, shape, 2048, found)

    # Each call's logits, row bounds, indices and scratch: copies past twice
    # a 256 MiB cache.
    call = 4 * rows * (stride + 2 - decoding + 512) + scratch
    assert (record["copies"], record["footprint_bytes"]) == (copies, copies * call)


def test_a_top_k_leaf_whose_size_query_raises_refuses_and_its_point_is_timed(
    monkeypatch,
):
    # aiter's top-k module fails to build: planning asks its size query, and
    # the leaf refuses by name while the GEMM beside it is timed.
    from aiter.ops import topk

    def query(*q):
        raise RuntimeError("module_top_k_per_row failed to build")

    monkeypatch.setattr(topk, "topk_ob_workspace_size", query)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops, "_function", lambda name: lambda **kwargs: None)
    monkeypatch.setattr(ops, "_kernels", lambda fn, kwargs: (["k"], [None], 1.0))
    monkeypatch.setattr(
        ops, "_replay", lambda fn, calls, flush=None: [1.0] * ops.REPEATS
    )
    ints = [("numRows", 4), ("stride0", 8), ("k", 2), ("stable", True)]
    scratch = ("workspace", _t([1], "activation", [1], "torch.uint8"))
    top_k = _leaf(
        "aiter._top_k_per_row_prefill.default",
        ("logits", _t([4, 8], "activation")),
        *ints,
        scratch,
    )
    gemm = _leaf("aiter.gemm", ("x", _t([2, 8], "activation")))
    found = ops.leaves(_graph(top_k, gemm, layers=1)["region"])
    placed = SimpleNamespace(block_size=16, batch=lambda view, b, s: (b, s))

    got = ops.Stub(_Runner(), 1000).point(placed, prefill(6, 2), 20, found)

    by_op = {record["op"]: record for record in got}
    assert by_op["aiter._top_k_per_row_prefill.default"]["refused"] == (
        "RuntimeError: module_top_k_per_row failed to build"
    )
    gemm = by_op["aiter.gemm"]
    assert "refused" not in gemm and gemm["cold_ns"] == 1.0


@pytest.mark.parametrize(
    "rows, stride, buffer, copies",
    [(2, 65536, 1 << 16, 256), (32, 98304, 1 << 20, 43), (128, 262144, 4 << 20, 4)],
)
def test_a_multi_block_top_k_leaf_counts_aiter_s_one_buffer_once(
    monkeypatch, rows, stride, buffer, copies
):
    # Every copy launches aiter's one cached multi-block buffer, sized as aiter
    # sizes it at 11 bits a pass (a 768-byte counter and 3 passes of 2048
    # 4-byte buckets a row, 256-byte aligned, plus 255) and rounded up to a
    # power of two: no copy's own bytes, so the footprint holds it once.
    from aiter.ops import topk
    from aiter.utility import graph_alloc

    stream = SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(topk, "topk_use_mulblocks", lambda *q: True)
    monkeypatch.setattr(topk, "topk_mb_workspace_size", lambda r, *q: 25344 * r + 255)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(topk, "persistent_alloc", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(graph_alloc, "_capture_id", lambda stream: None)
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda self, op, s, i, n: {"copies": n})
    vector = _t([rows], "activation", [1], "torch.int32")
    leaf = _leaf(
        "aiter._top_k_per_row_prefill.default",
        ("logits", _t([rows, stride], "activation", [stride, 1])),
        *[(s, vector) for s in ("rowStarts", "rowEnds")],
        ("indices", _t([rows, 512], "activation", [512, 1], "torch.int32")),
        *[("numRows", rows), ("stride0", stride), ("k", 512)],
        ("workspace", _t([1], "activation", [1], "torch.uint8")),
    )
    found = ops.leaves(_graph(leaf, layers=1)["region"])
    placed = SimpleNamespace(block_size=256, batch=lambda view, b, s: (b, s))
    topk._get_topk_mb_workspace_keyed.cache_clear()

    [record] = ops.Stub(_Runner(), 256 << 20).point(placed, prefill(6, 2), 2048, found)
    topk._get_topk_mb_workspace_keyed.cache_clear()

    # Each call's logits, row bounds and indices: copies past twice a 256 MiB
    # cache, and the one buffer.
    footprint = copies * 4 * rows * (stride + 2 + 512) + buffer
    assert (record["copies"], record["footprint_bytes"]) == (copies, footprint)


def _profiled(events):
    """A profile whose chrome trace holds `events`, each (category, name, start)
    of 1 us."""
    trace = [
        {"cat": c, "name": n, "ts": t, "dur": 1.0, "args": {}} for c, n, t in events
    ]
    text = json.dumps({"traceEvents": trace})
    return SimpleNamespace(
        export_chrome_trace=lambda path: pathlib.Path(path).write_text(text)
    )


def _device(names):
    """`names` as a profile's device activity in start order, a copy's as a copy."""
    return [
        ("gpu_memcpy" if n.startswith(ops.COPY) else "kernel", n, i)
        for i, n in enumerate(names)
    ]


def test_a_copy_the_profiler_misses_at_one_context_does_not_change_the_kind(
    monkeypatch,
):
    # The same leaf at two contexts of one width, cold time flat: the profiler
    # recorded its device-to-device copy at one and missed it at the other.

    profiled = {
        2436: [
            "Memcpy DtoD (Device -> Device)",
            "attn",
            "Memcpy HtoD (Host -> Device)",
        ],
        452: ["attn"],
    }

    @contextlib.contextmanager
    def profile(activities):
        names = profiled[context][::-1]
        yield _profiled([("cpu_op", "aten::copy_", -1), *_device(names)])

    monkeypatch.setattr("torch.profiler.profile", profile)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    records = []
    for context in profiled:
        kernels, _, _ = ops._kernels(lambda: None, {})
        records.append(
            {"shape": "decode B=2", "context": context, "op": "aiter.attn"}
            | {"leaf": "l", "kernels": kernels, "cold_ns": 31_700.0}
        )

    assert [r["kernels"] for r in records] == [["attn"], ["attn"]]
    assert ops._dependent(records) == {"aiter.attn": False}


def test_the_barriers_all_reduce_ends_before_a_calls_kernels_are_profiled(
    monkeypatch,
):
    # The barrier's all-reduce runs on NCCL's stream; a profile started while
    # it is still on the device records its kernel among the call's.
    order = []

    @contextlib.contextmanager
    def profile(activities):
        order.append("profile")
        yield _profiled([])

    monkeypatch.setattr("torch.profiler.profile", profile)
    monkeypatch.setattr(ops, "_together", lambda: order.append("all-reduce"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: order.append("wait"))

    ops._kernels(lambda: order.append("call"), {})

    assert order == ["all-reduce", "wait", "profile", "call", "wait"]


@pytest.mark.parametrize(
    "profiles, got",
    [
        ([["nccl"], ["bmm"], ["bmm"]], ["bmm"]),  # all-reduce kept, call dropped
        ([[], ["bmm"], ["bmm"]], ["bmm"]),  # the call's kernel dropped
        ([[], []], []),  # a view launches none
        ([["a"], ["b"], ["a"], ["b"]], None),
    ],
)
def test_a_calls_kernels_are_what_two_profiles_in_a_row_name(
    profiles, got, monkeypatch
):
    # ROCm's profiler, under load, can drop a call's kernel from its profile and
    # keep the barrier's all-reduce in its place
    left = iter(profiles)

    def kernels(fn, kwargs):
        names = next(left)
        return names, [None] * len(names), 1.0

    monkeypatch.setattr(ops, "_kernels", kernels)

    if got is None:
        with pytest.raises(ValueError, match="no two profiles in a row of 4"):
            ops._identity(None, {})
    else:
        assert ops._identity(None, {}) == (got, [None] * len(got), 1.0)


GEMM, COPIED = "gemm_a8w8_blockscale", "Memcpy DtoD (Device -> Device)"


def _timed(monkeypatch, cold_ns):
    """`Stub._time`'s record of a leaf of one copy whose graph times `cold_ns`
    a call."""
    monkeypatch.setattr(ops, "_together", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    stub = ops.Stub(_Runner(), 10_000)
    stub.placed = [(fctx.ForwardContext(), {})]
    with (
        patch.object(ops, "_function", return_value=lambda **kwargs: None),
        patch.object(ops, "_replay", return_value=[cold_ns] * ops.REPEATS),
    ):
        return stub._time({"op": "x", "args": {"n": 1}}, "sig", [{}], 1)


@pytest.mark.parametrize(
    "profiles, cold_ns, got",
    [
        # two profiles in a row recorded nothing of a GEMM its graph timed
        ([[], [], [], [GEMM], [GEMM]], 1.0, [GEMM]),
        ([[]] * 6, 1.0, None),
        ([[], []], 0.0, []),  # a view: its graph is empty
        ([[COPIED]] * 4, 1.0, []),  # a copy alone: no kernel, yet device work
    ],
)
def test_a_leaf_its_graph_times_names_the_kernels_two_profiles_recorded(
    profiles, cold_ns, got, monkeypatch
):
    # A profile holds the device events ROCm's profiler recorded of one call.
    left = iter(profiles)

    @contextlib.contextmanager
    def profile(activities):
        yield _profiled(_device(next(left)))

    monkeypatch.setattr("torch.profiler.profile", profile)

    if got is None:
        with pytest.raises(ValueError, match="no two profiles in a row of 4"):
            _timed(monkeypatch, cold_ns)
    else:
        assert _timed(monkeypatch, cold_ns)["kernels"] == got


def test_a_batch_takes_the_blocks_and_slots_it_is_placed_at(rule):  # noqa: F811
    line = _line([[1, 40, True], [1, 17, True]])

    batch = rule("qwen3_next").batch(line, block=10, slot=3)

    assert [list(table) for table in batch.block_tables] == [[10, 11, 12], [13, 14]]
    assert batch.state_slots == [[3], [4]]
    with pytest.raises(ValueError, match="hold 15 KV blocks .* the pool has 14"):
        rule(blocks=14).batch(line, block=10)


@pytest.mark.parametrize(
    "shape, context, rows",
    [
        # Four rows of 40 tokens take 12 of the pool's 14 blocks.
        (decode(4), 40, [[1, 40, True]] * 4),
        # Four of 100 would take 28: the first keeps 7, three share the rest.
        (decode(4), 100, [[1, 100, True]] + [[1, 32, True]] * 3),
        # 51 prefill tokens over two rows, the capture's split, 30 cached before each.
        (prefill(51, 2), 30, [[26, 56, False], [25, 55, False]]),
        (prefill(51, 2), None, [[26, 26, False], [25, 25, False]]),
    ],
)
def test_point_rows_turn_ragged_past_the_pool(rule, shape, context, rows):  # noqa: F811
    got = ops.point_rows(shape, context, 14, 16)

    assert got == rows
    rule(blocks=14).batch({"rows": got, "produces_output": True})


def test_a_point_runs_and_records_the_rows_the_pool_holds(monkeypatch):
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    runner, views = _Runner(), []
    placed = SimpleNamespace(
        block_size=16,
        batch=lambda view, block, slot: views.append(view["rows"]) or (block, slot),
    )
    stub = ops.Stub(runner, 10_000)
    x = ("self", _t([2, 3], "activation"))
    found = ops.leaves(_graph(_leaf("aten.neg.default", x), layers=1)["region"])

    [record] = stub.point(placed, decode(2), 600, found)

    # 38 blocks a row, 64 in the pool: the second row takes the 26 left.
    assert views == [[[1, 600, True], [1, 416, True]]]
    assert record["rows"] == views[0]


def test_a_ragged_point_runs_its_rows_at_their_longest_or_refuses_past_the_pool(
    monkeypatch,
):
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    seen = []

    def call(stub, op, sig, instances, n):
        seen.append(stub._copy(op, sig, instances, 0)[0]["max_ctx_len"])
        return {}

    monkeypatch.setattr(ops.Stub, "_time", call)
    runner, views = _Runner(), []
    placed = SimpleNamespace(
        block_size=16,
        batch=lambda view, block, slot: views.append(view["rows"]) or (block, slot),
    )
    stub = ops.Stub(runner, 10_000)
    x = [("self", _t([2, 3], "activation")), ("max_ctx_len", ir.Affine(1, 0))]
    found = ops.leaves(_graph(_leaf("aten.neg.default", *x), layers=1)["region"])

    # Rows of 600 and 300 tokens, their mean 750 permille of 600: 57 blocks.
    [record] = stub.point(placed, decode(2), (600, 750), found)
    # Rows of 600 and 480, at 900 permille, would take 68 of the pool's 64.
    [refused] = stub.point(placed, decode(2), (600, 900), found)

    assert views == [[[1, 600, True], [1, 300, True]]] == [record["rows"]]
    assert seen == [600]  # an integer affine in context takes the longest row's
    assert refused["refused"] == "its rows need more than the pool's 64 KV blocks"


#: Five DSpark drafts: a decode row verifies six tokens. No draft config: no
#: draft window (`spec_decode.draft_window`) keeps per-request state.
DSPARK5 = SimpleNamespace(
    num_speculative_tokens=5, use_dspark=lambda: True, draft_model_hf_config=None
)


@pytest.mark.parametrize("context", [2048, 65536])
@pytest.mark.parametrize("rung", [2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 40, 48, 56, 64])
def test_each_rung_s_least_mean_point_under_a_drafter_reaches_its_leaves(
    rule, monkeypatch, rung, context  # noqa: F811
):
    # The least mean leaves a row past the first fewer tokens than the six it
    # verifies, or none: it holds a cached token and its six, so ATOM's rule
    # builds the batch.
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", {})
    monkeypatch.setattr(ops.Stub, "_time", lambda *_: {"cold_ns": 1.0})
    drafting = rule(blocks=1 << 15, max_model_len=1 << 17, speculative_config=DSPARK5)
    built = []

    def batch(view, block, slot):  # ATOM's rule builds it, the stand-in prepares
        built.append(drafting.batch(view, block, slot))
        return block, slot

    placed = SimpleNamespace(block_size=16, drafts=drafting.drafts, batch=batch)
    runner = _Runner()
    runner.config.num_kvcache_blocks = 1 << 14
    x = ("self", _t([2, 3], "activation"))
    found = ops.leaves(_graph(_leaf("aten.neg.default", x), layers=1)["region"])
    least = ops._means(rung)[0]

    [record] = ops.Stub(runner, 10_000).point(
        placed, decode(rung), (context, least), found
    )

    assert "refused" not in record and built
    first, *rest = record["rows"]
    assert first == [6, context + 5, True]
    assert len(rest) == rung - 1 and all(q == 6 < c for q, c, _ in rest)


@pytest.mark.parametrize(
    "spec, verifies, context, rows",
    [
        # 62 permille of 65536 over 16 rows leaves the 15 past the first none:
        # each holds its token, or, under 5 drafts, the 6 it verifies past a
        # cached one, or the 3 of a shape that states 2.
        (None, None, (65536, 62), [[1, 65536, True]] + [[1, 1, True]] * 15),
        (DSPARK5, None, (65536, 62), [[6, 65541, True]] + [[6, 7, True]] * 15),
        (DSPARK5, 2, (65536, 62), [[3, 65538, True]] + [[3, 4, True]] * 15),
        # 94 permille leaves them 2202 each, past either query.
        (None, None, (65536, 94), [[1, 65536, True]] + [[1, 2202, True]] * 15),
        (DSPARK5, None, (65536, 94), [[6, 65541, True]] + [[6, 2202, True]] * 15),
    ],
)
def test_a_ragged_row_holds_its_share_of_the_mean_or_its_query_past_it(
    rule, spec, verifies, context, rows  # noqa: F811
):
    drafts = spec.num_speculative_tokens if spec else 0

    shape = decode(16)._replace(verifies=verifies)
    got = ops.point_rows(shape, context, 1 << 20, 16, drafts=drafts)

    assert got == rows
    built = rule(blocks=1 << 15, max_model_len=1 << 17, speculative_config=spec)
    built.drafts = drafts if verifies is None else verifies
    built.batch({"rows": got, "produces_output": True})


@pytest.mark.parametrize(
    "argv, refusal",
    [
        (["--width", "4", "--context", "9", "--gpu", "0,1"], "names 2 GPUs"),
        (["--context", "9", "--gpu", "0"], "name a shape"),
        (["--width", "4", "--gpu", "0"], "a decode shape needs --context"),
    ],
)
def test_measure_ops_refuses_before_it_touches_a_gpu(tmp_path, argv, refusal):
    argv += ["--llc-mib", "256", "--store", str(tmp_path), "--out", str(tmp_path / "o")]

    with pytest.raises(SystemExit, match=f"^compass measure ops: .*{refusal}"):
        cli.main(["measure", "ops", *argv])
    assert not (tmp_path / "o").exists()


def test_a_measured_point_is_keyed_by_the_spec_of_the_platform_it_ran_on(
    tmp_path, monkeypatch
):
    spec = MachineSpec.from_mapping(
        json.loads((TREE / "tests/compass/machines/mi308x-node2.json").read_text())
    )
    stack = spec.value("device.software_pinned_to")
    name, arch = spec.value("device.name"), spec.value("device.arch")
    run = {
        "device": [{"index": 6, "name": name, "arch": arch}],
        "stack": stack,
        "ptl": spec.values.get("device.ptl", "disabled"),
        "host_key": {"model": "sha256:" + "0" * 64, "host_cpu": "cpu", "atom": "a"},
        "source": {"revision_kind": "tree", "revision": "a" * 40},
    }
    layout = {"dp": 1, "pp": 1, "pcp": 1, "tp": 1, "decode_context_parallel_size": 1}
    layout |= {"enable_expert_parallel": False, "enable_dp_attention": False}
    monkeypatch.setattr("compass.engines.atom.run.memory.key_fields", lambda c: layout)
    monkeypatch.setattr(
        "compass.engines.atom.run.step_grid.keyed", lambda c: {"level": 0}
    )
    store = ArtifactStore(str(tmp_path / "store"))
    key = ops.keys(None, run)
    measured = {"shape": "decode B=2", "context": 9, "leaf": "a", "cold_ns": 1.0}
    refused = measured | {"leaf": "b", "refused": "no"}

    ops.publish(
        store, key, None, run, "compass measure ops", [measured, refused], tmp_path
    )

    at = key("decode B=2", 9, "a")
    assert at.kind is Kind.OP_MEASUREMENT
    platform = keyed_platform(Kind.OP_MEASUREMENT, machine_platform(spec))
    assert platform.items() <= at.values.items()
    assert at.values["source_root"] == "atom_py-a"
    assert store.directory_for(at).exists()
    assert not store.directory_for(key("decode B=2", 9, "b")).exists()
    lines = [json.loads(x) for x in (tmp_path / "ops.jsonl").read_text().splitlines()]
    assert [x["token"] for x in lines] == [
        at.token(),
        key("decode B=2", 9, "b").token(),
    ]


def test_the_capture_child_starts_with_every_gpu_hidden_below_hip(monkeypatch):
    # The capture sets HIP_VISIBLE_DEVICES itself, so only ROCm's own mask
    # keeps it off every GPU.
    started = {}
    monkeypatch.setattr(ops, "_child", lambda fn, argv: started.update(os.environ))
    monkeypatch.setattr(
        "compass.engines.atom.capture.forward.device_arch", lambda: "gfx942"
    )
    config = SimpleNamespace(model="m", tensor_parallel_size=1)

    ops._capture(config, [decode(4)], "store")

    assert started["ROCR_VISIBLE_DEVICES"] == ""


def test_atom_s_arguments_read_alike_in_either_spelling(
    monkeypatch, tmp_path, model_dir  # noqa: F811
):
    # ATOM's server accepts either spelling of each long flag; so do the benches.
    class Read(Config):
        def __post_init__(self):  # resolving reads a full model config, absent here
            pass

    monkeypatch.setattr("atom.config.Config", Read)
    started = []
    monkeypatch.setattr(ops, "_child", lambda fn, argv: started.append(argv))
    monkeypatch.setattr(
        "compass.engines.atom.capture.forward.device_arch", lambda: "gfx942"
    )
    configs = []
    shape = ["--width", "4", "--context", "9", "--gpu", "0", "--llc-mib", "256"]
    shape += ["--store", str(tmp_path), "--out", str(tmp_path / "o")]
    for kv, tp in [
        ("--kv-cache-dtype", "--tensor_parallel_size"),
        ("--kv_cache_dtype", "--tensor-parallel-size"),
    ]:
        atom_args = ["--model", str(model_dir), kv, "fp8", tp, "2"]
        configs.append(measure.atom_config(atom_args))
        ops._capture(configs[-1], [decode(4)], "store", atom_args=atom_args)
        with pytest.raises(ValueError, match="arguments resolve 2 ranks"):
            ops.main([*shape, "--", *atom_args])

    assert vars(configs[0]) == vars(configs[1])
    assert (configs[0].kv_cache_dtype, configs[0].tensor_parallel_size) == ("fp8", 2)
    first, second = (argv[: argv.index("--")] for argv in started)
    assert first == second and first[first.index("--tp") + 1] == "2"
