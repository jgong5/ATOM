# SPDX-License-Identifier: MIT
"""`compass measure ops`' snapshot of a point's placements: none of DeepSeek-V4.1's
score workspace, which ATOM sizes by the batched tokens and `max_model_len`
and passes whole to `unit_table`, its tile table's writer, and a leaf's views
at the placements its copies read alone."""

import dataclasses
from types import SimpleNamespace

import torch
from test_bench_ops import KEY, _graph, _leaf, _Runner, _t

from atom.utils import forward_context as fctx
from compass.engines.atom.bench import ops
from compass.engines.atom.capture.forward import decode
from compass.pricing.op import ir
from compass.pricing.op.ir.nodes import Reduced

I32 = "torch.int32"
UNIT_TABLE = "atom.model_ops.deepseek_v41.unit_table:unit_table"
TOKENS, BLOCK, PLACEMENTS = 4, 128, 3


@dataclasses.dataclass
class _Step:
    """A pass's step, as V4.1's `BatchStep` memoizes its tile tables."""

    tiles: dict


class _Scored(_Runner):
    """`_Runner` whose forward context holds V4.1's paged cache and its score
    workspace: a ratio's tile table, `TOKENS` rows of one tile a block of
    `max_model_len`, whose first row each preparation rewrites with the
    batch's blocks, and its step that row, as `unit_tiles` writes a pass's
    table."""

    def __init__(self, max_model_len):
        super().__init__()
        columns = max_model_len // BLOCK
        tiles = torch.zeros(TOKENS * columns, dtype=torch.int32)
        self.workspace = SimpleNamespace(_tiles={1: tiles})

    def prepare_model(self, batch):
        prepared = super().prepare_model(batch)
        tiles = self.workspace._tiles[1]
        row = tiles[: tiles.numel() // TOKENS].fill_(batch[0])
        meta = fctx.get_forward_context().attn_metadata
        meta.cache = SimpleNamespace(workspace=self.workspace)
        meta.step = _Step({1: row})
        return prepared


def _placed(max_model_len):
    """A stub's placements of a point whose leaves are `unit_table`, taking the
    score workspace whole as the capture records it, and a reader of the
    batch's block tables, beside a `_Scored` runner at `max_model_len`."""
    runner = _Scored(max_model_len)
    tiles = runner.workspace._tiles[1]
    held = Reduced("builtins:dict", ((1, _t([tiles.numel()], "metadata", dtype=I32)),))
    workspace = Reduced("types:SimpleNamespace", (("_tiles", held),))
    stub = ops.Stub(runner, 10_000)
    stub.leaves = ops.leaves(
        _graph(
            _leaf(UNIT_TABLE, ("workspace", workspace), ("ratio", 1)),
            _leaf("aten.add.Tensor", ("self", _t([4, 8], "metadata", dtype=I32))),
            layers=1,
        )["region"]
    )
    for p in range(PLACEMENTS):
        stub._prepare((4 * p + 1, 2 * p))
    return runner, stub


def _cloned(runner, stub) -> int:
    """Bytes of the storages the stub's placements hold apart from the
    runner's own buffers: what its snapshot cloned."""
    live = [*runner.forward_vars.values(), runner.positions]
    live = {
        t.untyped_storage().data_ptr()
        for t in [*live, *runner.workspace._tiles.values()]
    }
    held = {}
    for snap, views in stub.placed:
        tensors = [v for _, v in views.values() if torch.is_tensor(v)]
        tensors += [snap.attn_metadata.block_tables, snap.context.positions]
        tensors += snap.attn_metadata.step.tiles.values()
        for t in tensors:
            storage = t.untyped_storage()
            if storage.data_ptr() not in live:
                held[storage.data_ptr()] = storage.nbytes()
    return sum(held.values())


def test_a_snapshot_clones_none_of_the_score_workspace_max_model_len_widens():
    # a tile table 16 times as wide
    short, long = (_cloned(*_placed(n)) for n in (1 << 14, 1 << 18))

    assert short == long > 0


def test_unit_table_writes_atom_s_workspace_and_a_reader_keeps_its_placement_s_blocks():
    runner, stub = _placed(1 << 14)
    by_op = {op["op"]: (sig, op, inst) for sig, (op, inst) in stub.leaves.items()}
    sig, op, instances = by_op[UNIT_TABLE]

    kwargs, _ = stub._copy(op, sig, instances, 0)

    live = runner.workspace._tiles[1]
    assert kwargs["workspace"]._tiles[1].data_ptr() == live.data_ptr()
    sig, op, _ = by_op["aten.add.Tensor"]
    for p, (_, views) in enumerate(stub.placed):
        name, view = views[sig, "self"]
        assert name == "block_tables" and set(view.flatten().tolist()) == {4 * p + 1}


class _Tabled(_Runner):
    """`_Runner` with a 16 KiB metadata buffer each preparation fills with the
    batch's first block, plus one."""

    def __init__(self, contexts):
        super().__init__(contexts)
        self.forward_vars["tables"] = torch.zeros(4096, dtype=torch.int32)

    def prepare_model(self, batch):
        self.forward_vars["tables"].fill_(batch[0] + 1)
        return super().prepare_model(batch)


def test_a_point_clones_a_leaf_s_views_at_the_placements_its_copies_read(
    monkeypatch,
):
    # `test_bench_ops`' point of two layers' KV, whose leaf's 10 copies take 5
    # placements; a leaf reading the 16 KiB buffer whole takes one copy past
    # twice the 5000-byte cache, at the first placement
    layers = {f"model.layers.{i}.attn": SimpleNamespace(layer_num=i) for i in (0, 1)}
    kv = {f"layer_{i}": SimpleNamespace(k_cache=torch.zeros(64, 16, 4)) for i in (0, 1)}
    monkeypatch.setattr(fctx._forward_kv_cache_context, "kv_cache_data", kv)
    found = ops.leaves(
        _graph(
            _leaf(
                "aten.nowhere.default",
                ("q", _t([2, 4], "activation")),
                ("layer", ir.ContextRef(KEY)),
                key=KEY,
            ),
            _leaf("aten.add_.Tensor", ("self", _t([2, 2048], "metadata", dtype=I32))),
            layers=2,
        )["region"]
    )
    placed = SimpleNamespace(
        block_size=16, batch=lambda view, block, slot: (block, slot)
    )
    held = {}

    def timed(stub, op, sig, instances, n):
        # every copy `_time` builds, at the placement `_copy` takes it from
        copies = [stub._copy(op, sig, instances, c)[0] for c in range(n)]
        views = [{s for s, _ in v} for _, v in stub.placed]
        held[op["op"]] = [p for p, sigs in enumerate(views) if sig in sigs], copies
        return {"cold_ns": 1.0}

    monkeypatch.setattr(ops.Stub, "_time", timed)

    got = ops.Stub(_Tabled(layers), 5_000).point(placed, decode(2), 20, found)

    assert {r["placements"] for r in got} == {5} and not any(
        "refused" in r for r in got
    )
    at, [copy] = held["aten.add_.Tensor"]
    assert at == [0] and set(copy["self"].flatten().tolist()) == {1}
